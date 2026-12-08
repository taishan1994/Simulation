"""Replay native T05 and apply the C640 benchmark's mean latency thresholds."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import cache
from pathlib import Path
from statistics import fmean

from k31_inferencex_check import percentile
from k31_vllm_closed_search import LIMITS, PROFILE, prepare_workloads, read_json, summarize
from k31_vllm_search import DECODE, PREFILL, SCENARIOS, VllmTiming, simulate

WINDOWS = ((20261128, 600), (20261129, 1200))


@cache
def timing():
    prefill = VllmTiming(PREFILL[0])
    decode = VllmTiming(DECODE[1], draft_tokens=4)
    decode.acceptance = 3.46
    return prefill, decode


def run(task):
    seed, start, stop, counts = task
    p, d = timing()
    calibration = read_json(PROFILE)['prefill_calibration']
    scale, bandwidth, *_ = SCENARIOS['optimistic']
    rows = []
    for count, trace, deps in prepare_workloads(counts, calibration, seed=seed):
        data = simulate(trace, LIMITS, 1, 2, p, d, scale, bandwidth, d_count=2,
                        include_completions=True, first_token_on_decode=True, prefill_batch_tokens=16384,
                        prefill_batch_time_scale=calibration['prefill_time_scale'],
                        replay_dependencies=deps, replay_end=stop, vllm_prefill_priority=True,
                        release_prefill_slot_on_compute=True)
        done = [r | {'finish': r['first'] + r['tpot'] * (r['output'] - 1)} for r in data['completions']]
        arrivals = [r for r in done if start <= r['time'] < stop]
        assert arrivals and all(r['output'] > 0 for r in arrivals)
        tpots = [r['tpot'] * 1000 for r in arrivals if r['output'] > 1]
        ratio = percentile(((r['finish'] - r['time']) / r['output'] for r in arrivals), .90)
        ttft, tpot = fmean(r['ttft'] for r in arrivals), fmean(tpots)
        baseline = summarize(done, start, stop, 32)
        rows.append(dict(concurrency=count, seed=seed, start=start, end=stop, ttft_mean_s=ttft,
                         tpot_mean_ms=tpot, pass_mean=ttft <= 10 and tpot <= 50,
                         ttft_n=len(arrivals), tpot_n=len(tpots),
                         tok_s_gpu=baseline['output_tokens_per_s'] / 32,
                         e2e_interactivity_p90=1 / ratio, **baseline))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--levels', nargs='+', type=int, required=True)
    parser.add_argument('--jobs', type=int, default=7)
    parser.add_argument('--duration', type=int, choices=(600, 900), default=900)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    batches = [args.levels[i:i+3] for i in range(0, len(args.levels), 3)]
    tasks = [(seed, start, start + args.duration, levels) for levels in batches for seed, start in WINDOWS]
    with args.output.open('w', newline='', encoding='utf-8') as stream, ProcessPoolExecutor(max_workers=args.jobs) as pool:
        writer = None
        for rows in pool.map(run, tasks):
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            print([(r['concurrency'], r['seed'], round(r['ttft_mean_s'], 3),
                    round(r['tpot_mean_ms'], 3), r['pass_mean']) for r in rows], flush=True)


if __name__ == '__main__':
    main()
