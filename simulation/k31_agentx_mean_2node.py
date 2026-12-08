"""CPU-only AgentX A/B using pinned AISimulate SOL kernels on two HGX B300."""
import argparse
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import cache, lru_cache
from heapq import heappop, heappush
from itertools import count
import math
from pathlib import Path
import random
from statistics import fmean

from k31_agentx_mean_4node import WINDOWS, timing
from k31_inferencex_check import percentile
from k31_vllm_closed_search import LIMITS, PROFILE, REPLAY, dependency_plan, prepare_workloads, read_json, summarize
from k31_vllm_search import SCENARIOS, Shape, VllmTiming, simulate

BUDGET = 16384
CHUNK = 4096
ACCEPT = 3.46
WIDTH = 5
SCALE, LINK, *_ = SCENARIOS['optimistic']


@cache
def aggregate_model():
    return VllmTiming(Shape('kseo_tp8', 'aggregated', 8, 8, running=64, utilization=.97), draft_tokens=4)


def token_bucket(value, unit):
    return (value + unit//2)//unit*unit


@lru_cache(maxsize=32768)
def step_time(n_p, p_tokens, p_kv, n_d, d_context, prefill_scale):
    m = aggregate_model()
    batch = {'num_prefill_requests': n_p, 'sum_prefill_tokens': p_tokens,
             'sum_prefill_kv_tokens': p_kv, 'num_decode_requests': n_d*WIDTH,
             'sum_decode_kv_tokens': n_d*WIDTH*d_context}
    target = m.estimator.estimate_forward_pass_time_ms([{'version': 1, 'scheduled_requests': batch}])
    if not target or target <= 0:
        raise RuntimeError(f'Invalid native mixed-step timing: {batch}, {target}')
    p_fraction = p_tokens/(p_tokens+n_d*WIDTH)
    adjust = 1 + (1.10*prefill_scale-1)*p_fraction
    draft = 0.20*m.estimator.static_phase_latency(batch_size=n_d, input_tokens=d_context,
                                                 output_tokens=2, prefill=False) if n_d else 0
    return SCALE*(target*adjust + draft)/1000


@cache
def fixture_lanes():
    rows = [{'start': s, 'end': e, 'ri': ri, 'cid': branch,
             'srcKind': 'weka_main' if main else 'subagent', 'srcOuter': turn,
             'input': ni, 'output': no, 'mapped_potential': pre}
            for s,e,ri,branch,main,turn,ni,no,pre in read_json(REPLAY)['rows']]
    _, dag = dependency_plan(rows, 660, include_lane_assignments=True)
    return tuple(dag['lane_by_session'][r['ri']] for r in rows), dag['observed_lanes']


def simulate_tp8(trace, deps, routes, stop, prefill_scale):
    m = aggregate_model()
    serial = count()
    heap = []
    successors = defaultdict(list)
    pending = {child: len(edges) for child, edges in deps.items()}
    ready_at = defaultdict(float)
    waiting = [deque(), deque()]
    active = [{}, {}]
    used_pages = [0, 0]
    busy = [False, False]
    host_wake = [None, None]
    completion = []
    mixed_steps = step_count = 0

    def emit(when, kind, item):
        if kind != 'arrival' or when < stop:
            heappush(heap, (when, next(serial), kind, item))

    for r in trace:
        if r['i'] not in deps:
            emit(r['time'], 'arrival', r['i'])
    for child, edges in deps.items():
        for parent, milestone, delay in edges:
            successors[parent, milestone].append((child, delay))

    def release(now, idx, milestone):
        for child, delay in successors[idx, milestone]:
            ready_at[child] = max(ready_at[child], now + delay)
            pending[child] -= 1
            if pending[child] == 0:
                emit(ready_at[child], 'arrival', child)

    def schedule(now, node):
        nonlocal mixed_steps, step_count
        if busy[node]:
            return
        live = active[node]
        queue = waiting[node]
        while queue and len(live) < m.state_slots:
            request = queue[0]
            # Shared KV pool. Reserve each admitted request's prompt plus output to avoid preemption.
            pages = m.pages(request['input']+request['output'])
            if pages > m.kv_pages:
                raise ValueError(f'Request {request["i"]} exceeds one worker KV capacity')
            if used_pages[node]+pages > m.kv_pages:
                break
            queue.popleft()
            used_pages[node] += pages
            request.update(pages=pages, cursor=min(request['input']-1, request['prefix_hit']),
                           generated=0, rounds=0, first=None,
                           ready=now+request['prefill_host_s'], queue=now-request['time'])
            live[request['i']] = request
        decodes = [r for r in live.values() if r['first'] is not None]
        budget = BUDGET-WIDTH*len(decodes)
        prefills = []
        for r in live.values():
            if r['first'] is not None or r['ready'] > now or budget == 0:
                continue
            chunk = min(CHUNK, r['input']-r['cursor'], budget)
            prefills.append((r, chunk))
            budget -= chunk
        if not prefills and not decodes:
            if live:
                next_wake = min(r['ready'] for r in live.values())
                if host_wake[node] != next_wake:
                    host_wake[node] = next_wake
                    emit(next_wake, 'host_ready', node)
            return
        p_tokens = sum(chunk for _, chunk in prefills)
        p_kv = sum(r['cursor']*chunk for r, chunk in prefills)*len(prefills)//max(1,p_tokens)
        d_context = (sum(r['input']+r['generated'] for r in decodes)+len(decodes)-1)//max(1,len(decodes))
        seconds = step_time(len(prefills), p_tokens, token_bucket(p_kv, 512),
                            len(decodes), max(512, token_bucket(d_context,512)), prefill_scale)
        step_count += 1
        mixed_steps += bool(prefills and decodes)
        busy[node] = True
        emit(now+seconds, 'step', (node, prefills, decodes))

    def finish(now, node, r):
        completion.append(r | {'ttft': r['first']-r['time'], 'finish': now,
                               'tpot': (now-r['first'])/max(1,r['output']-1)})
        used_pages[node] -= r['pages']
        del active[node][r['i']]
        release(now, r['i'], 'complete')

    while heap:
        now, _, kind, item = heappop(heap)
        if kind == 'arrival':
            node = routes[item]
            waiting[node].append(trace[item] | {'time': now})
            release(now, item, 'dispatch')
        elif kind == 'host_ready':
            node = item
            if host_wake[node] != now:
                continue
            host_wake[node] = None
        else:
            node, prefills, decodes = item
            busy[node] = False
            for r, chunk in prefills:
                r['cursor'] += chunk
                if r['cursor'] == r['input']:
                    r['first'] = now
                    r['generated'] = 1
                    if r['output'] == 1:
                        finish(now, node, r)
            for r in decodes:
                r['rounds'] += 1
                r['generated'] = min(r['output'], 1+math.floor(r['rounds']*ACCEPT))
                if r['generated'] == r['output']:
                    finish(now, node, r)
        schedule(now, node)
    assert not any(active) and not any(waiting) and mixed_steps
    return completion, mixed_steps, step_count


def run(task):
    mode, seed, start, levels = task
    stop = start+900
    calibration = read_json(PROFILE)['prefill_calibration']
    prefill_scale = calibration['prefill_time_scale']
    if mode == 'tp8x2':
        fixture, lane_count = fixture_lanes()
        lanes = list(range(lane_count))
        random.Random(seed).shuffle(lanes)
    else:
        p, d = timing()
    rows = []
    for c, trace, deps in prepare_workloads(levels, calibration, seed=seed):
        if mode == 'tp8x2':
            placement = {lane: j%2 for j,lane in enumerate(lanes[:c])}
            routes = [placement[lane] for lane in fixture if lane in placement]
            assert len(routes) == len(trace)
            assert all(trace[i]['i'] == i for i in range(len(trace)))
            done, mixed, steps = simulate_tp8(trace, deps, routes, stop, prefill_scale)
        else:
            result = simulate(trace, LIMITS, 1, 1, p, d, SCALE, LINK, d_count=1,
                              include_completions=True, first_token_on_decode=True,
                              prefill_batch_tokens=BUDGET, prefill_batch_time_scale=prefill_scale,
                              replay_dependencies=deps, replay_end=stop, vllm_prefill_priority=True,
                              release_prefill_slot_on_compute=True)
            done = [r | {'finish': r['first']+r['tpot']*(r['output']-1)} for r in result['completions']]
            mixed, steps = 0, 0
        arrivals = [r for r in done if start <= r['time'] < stop]
        ttft = fmean(r['ttft'] for r in arrivals)
        tpot = fmean(1000*r['tpot'] for r in arrivals if r['output']>1)
        norm = percentile(((r['finish']-r['time'])/r['output'] for r in arrivals), .90)
        summary = summarize(done, start, stop, 16)
        rows.append(dict(mode=mode, concurrency=c, seed=seed, start=start, end=stop,
                         mean_ttft_s=ttft, mean_tpot_ms=tpot, pass_mean=ttft<=10 and tpot<=50,
                         tok_s_gpu=summary['output_tokens_per_s']/16, tok_s_user=1/norm,
                         mixed_steps=mixed, aggregate_steps=steps, **summary))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--levels', nargs='+', type=int, required=True)
    parser.add_argument('--modes', nargs='+', choices=('1p1d','tp8x2'), default=('1p1d','tp8x2'))
    parser.add_argument('--jobs', type=int, default=8)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tasks = [(mode, seed, start, args.levels[i:i+2])
             for i in range(0,len(args.levels),2) for mode in args.modes for seed,start in WINDOWS]
    with args.output.open('w',newline='',encoding='utf-8') as stream, ProcessPoolExecutor(max_workers=args.jobs) as pool:
        writer = None
        for rows in pool.map(run,tasks):
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            print([(r['mode'],r['concurrency'],r['seed'],round(r['mean_ttft_s'],2),
                    round(r['mean_tpot_ms'],2),round(r['tok_s_gpu'],1),r['pass_mean']) for r in rows], flush=True)


if __name__ == '__main__':
    main()
