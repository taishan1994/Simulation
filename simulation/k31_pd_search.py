"""Search eight-node TP8 P/D deployments with native AISim SOL timing."""

import argparse
import csv
import heapq
import itertools
import json
import math
import subprocess
import sys
from collections import deque
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / ".upstream"
SOURCE = ROOT / "aisimulate/python/aisim/src"
if not (SOURCE / "aisim_core").is_dir():
    SOURCE = UPSTREAM / "aisimulate/python/aisim/src"
MODEL_CONFIG = ROOT / "data/kimi-k31-checkpoint"
sys.path.insert(0, str(SOURCE))

from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel
from aisim_core.sdk.config_builders import build_model_config
from aisim_core.sdk.models import get_model

RANKS = 8
NODES = 8
PAGE = 64
PREFILL_CHUNK = 16_384
DECODE_QUANTUM = 16
SCENARIOS = {"sol": (1.0, 75), "middle": (1.5, 35), "slow": (2.5, 12.5)}
REFERENCES = {
    "recipe": "https://docs.sglang.io/cookbook/autoregressive/Moonshotai/Kimi-K3.1-Pro",
    "decode_preallocation": "https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/disaggregation/decode.py",
    "dcp_handoff": "https://github.com/sgl-project/sglang/pull/48741",
    "mooncake_handoff": "https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/disaggregation/mooncake/conn.py",
}


@dataclass(frozen=True)
class Shape:
    role: str
    dcp: int
    ep: int
    running: int
    extra_rows: int
    fraction: float
    state_ratio: float | None = None


PREFILL = Shape("prefill", 1, 1, 1, 0, 0.88, 0.80)
DECODE = (
    Shape("decode", 1, 1, 72, 16, 0.92),
    Shape("decode", 8, 1, 72, 16, 0.92),
    Shape("decode", 8, 2, 176, 16, 0.88),
)


class Timing:
    def __init__(self, model_dir, shape, reserve_bytes):
        self.shape = shape
        common = dict(
            tp=RANKS,
            dcp=shape.dcp,
            moe_tp_size=RANKS // shape.ep,
            moe_ep_size=shape.ep,
        )
        self.estimator = RustForwardPassPerfModel.best_available(
            ForwardPassPerfModelConfig(
                model=model_dir,
                system="b300_sxm",
                backend="sglang",
                backend_version="0.5.23",
                worker_type=shape.role,
                systems_paths=(str(SOURCE / "aisim_core/systems"),),
                estimation_mode="op_level",
                database_mode="SOL",
                **common,
            )
        )
        model = get_model(
            model_dir,
            build_model_config(
                RANKS, 1, 1, common["moe_tp_size"], shape.ep, dcp_size=shape.dcp
            ),
            "sglang",
        )
        self.state_bytes = int(model.get_kvcache_rank_bytes_per_sequence(0))
        self.token_bytes = model.get_kvcache_elements_per_token()
        self.weights_bytes = int(model.get_resident_weights_bytes())
        available = (
            int(288_400_343_040 * shape.fraction) - self.weights_bytes - reserve_bytes
        )
        if available <= 0:
            raise ValueError(f"no cache budget for {shape}")
        if shape.state_ratio is None:
            self.state_slots = shape.running + shape.extra_rows
        else:
            self.state_slots = (
                int(available * shape.state_ratio / (1 + shape.state_ratio))
                // self.state_bytes
            )
        self.kv_pages = (available - self.state_slots * self.state_bytes) // (
            PAGE * self.token_bytes
        )
        if min(self.state_slots, self.kv_pages) < 1:
            raise ValueError(f"invalid cache budget for {shape}")

    def pages(self, tokens):
        return math.ceil(tokens / (PAGE * self.shape.dcp))

    @cache
    def prefill_seconds(self, tokens):
        return (
            sum(
                self.estimator.predict_prefill_latency(
                    1, min(tokens, prefix + PREFILL_CHUNK), prefix
                )
                for prefix in range(0, tokens, PREFILL_CHUNK)
            )
            / 1000
        )

    @cache
    def decode_seconds(self, batch, context_bucket):
        return (
            self.estimator.static_phase_latency(
                batch_size=batch,
                input_tokens=context_bucket,
                output_tokens=2,
                prefill=False,
            )
            / 1000
        )


@dataclass
class Worker:
    timing: Timing
    pages: int = 0
    slots: int = 0
    compute: bool = False
    link_until: float = 0
    received: deque = field(default_factory=deque)
    running: list = field(default_factory=list)
    prefills: deque = field(default_factory=deque)
    pending_prefills: int = 0
    peak_pages: int = 0
    peak_slots: int = 0

    def reserve(self, pages, *, page_limit=None, active=True):
        self.pages += pages
        self.slots += int(active)
        self.peak_pages = max(self.peak_pages, self.pages)
        self.peak_slots = max(self.peak_slots, self.slots)
        assert (
            0
            < self.pages
            <= (self.timing.kv_pages if page_limit is None else page_limit)
            and 0 <= self.slots <= self.timing.state_slots
        )

    def release(self, pages):
        self.pages -= pages
        self.slots -= 1
        assert min(self.pages, self.slots) >= 0

    def fits(self, pages, *, page_limit=None):
        return (
            self.pages + pages
            <= (self.timing.kv_pages if page_limit is None else page_limit)
            and self.slots < self.timing.state_slots
        )


def handoff_bytes(prompt, prefill, decode):
    # KDA slices sum across the destination TP ranks irrespective of DCP.
    ranks = getattr(decode, "ranks", RANKS)
    state = ranks * decode.state_bytes
    kv = (
        math.ceil(prompt / PAGE)
        * PAGE
        * prefill.token_bytes
        * (ranks // decode.shape.dcp)
    )
    return state, kv


def p95(xs):
    return sorted(xs)[math.ceil(len(xs) * 0.95) - 1] if xs else None


def simulate(
    trace,
    traffic,
    rate,
    p_count,
    p_timing,
    d_timing,
    timing_factor,
    bandwidth,
    *,
    d_count=None,
    include_completions=False,
    prefill_batch_tokens=None,
    prefill_batch_time_scale=1.0,
    first_token_on_decode=False,
    replay_dependencies=None,
    replay_end=None,
    vllm_prefill_priority=False,
    release_prefill_slot_on_compute=False,
    async_prefill_admission=False,
):
    if prefill_batch_tokens is not None and prefill_batch_tokens < 1:
        raise ValueError("prefill batch token budget must be positive")
    if not math.isfinite(prefill_batch_time_scale) or prefill_batch_time_scale <= 0:
        raise ValueError("prefill batch time scale must be finite and positive")
    if release_prefill_slot_on_compute and prefill_batch_tokens is None:
        raise ValueError("separate Prefill slots require batched scheduling")
    if async_prefill_admission and not (
        release_prefill_slot_on_compute and vllm_prefill_priority
    ):
        raise ValueError(
            "async Prefill admission requires separate slots and running-first scheduling"
        )
    state_pages = (
        math.ceil(p_timing.state_bytes / (PAGE * p_timing.token_bytes))
        if release_prefill_slot_on_compute
        else 0
    )
    prefill_page_limit = p_timing.kv_pages + p_timing.state_slots * state_pages
    p_workers = [Worker(p_timing) for _ in range(p_count)]
    d_workers = [
        Worker(d_timing) for _ in range(NODES - p_count if d_count is None else d_count)
    ]
    sequence = itertools.count()
    successors = {}
    remaining_edges = {}
    released_at = {}
    events = []
    for req in trace:
        edges = replay_dependencies.get(req["i"], ()) if replay_dependencies else ()
        if edges:
            remaining_edges[req["i"]] = len(edges)
            for parent, milestone, delay in edges:
                successors.setdefault((parent, milestone), []).append((req, delay))
        else:
            events.append((req["time"] / rate, next(sequence), "arrival", req))
    heapq.heapify(events)
    waiting = deque()
    completed = []
    awaiting_decode = deque()
    blocked = {"prefill_pool": 0, "decode_state": 0, "decode_kv": 0}
    batch_steps = batch_requests = max_prefill_batch = 0
    cutoff = len(trace) // 5
    window = (trace[-1]["time"] - trace[cutoff]["time"]) / rate

    def emit(time, kind, item):
        heapq.heappush(events, (time, next(sequence), kind, item))

    def release_successors(now, index, milestone):
        for request, delay in successors.get((index, milestone), ()):
            child = request["i"]
            released_at[child] = max(released_at.get(child, 0.0), now + delay / rate)
            remaining_edges[child] -= 1
            if remaining_edges[child] == 0:
                when = released_at.pop(child)
                if replay_end is None or when < replay_end:
                    emit(when, "arrival", request)

    def complete(now, row, tpot):
        completed.append(dict(row, tpot=tpot))
        release_successors(now, row["i"], "complete")

    def ready_decode(pages):
        ready = [worker for worker in d_workers if worker.fits(pages)]
        if ready:
            return min(ready, key=lambda w: (w.slots, w.pages, w.link_until))
        with_slot = any(w.slots < d_timing.state_slots for w in d_workers)
        blocked["decode_kv" if with_slot else "decode_state"] += 1
        return None

    def handoff(now, req, p, pp, d, dp, started, prefill_end):
        state, kv = handoff_bytes(
            req["input"] - req.get("decode_host_tokens", 0), p_timing, d_timing
        )
        start = max(now, p.link_until, d.link_until)
        link_end = start + 0.0005 + (state + kv) / (bandwidth * 1e9)
        finish = link_end + req.get("decode_host_s", 0)
        p.link_until = d.link_until = (
            finish if prefill_batch_tokens is None else link_end
        )
        if release_prefill_slot_on_compute:
            emit(link_end, "prefill_release", (p, pp))
        emit(finish, "transfer", (req, p, pp, d, dp, started, prefill_end, state, kv))

    def start_prefill_batch(now, worker):
        nonlocal batch_steps, batch_requests, max_prefill_batch
        if worker.compute or not worker.prefills:
            return
        budget = prefill_batch_tokens
        chunk_limit = p_timing.prefill_chunk_tokens
        if vllm_prefill_priority and len(worker.prefills) == 1:
            chunk_limit = budget
        scheduled = []
        while budget and worker.prefills:
            if async_prefill_admission and worker.prefills[0][-1] is None:
                if worker.slots == worker.timing.state_slots:
                    break
                worker.pending_prefills -= 1
                worker.slots += 1
                worker.peak_slots = max(worker.peak_slots, worker.slots)
            req, pp, dp, prefix, started = worker.prefills.popleft()
            count = min(budget, chunk_limit, req["input"] - prefix)
            scheduled.append(
                (req, pp, dp, prefix, count, now if started is None else started)
            )
            budget -= count
        if not scheduled:
            return
        durations = tuple((prefix, count) for _, _, _, prefix, count, _ in scheduled)
        latency = (
            p_timing.prefill_batch_seconds(durations)
            * timing_factor
            * prefill_batch_time_scale
        )
        worker.compute = True
        batch_steps += 1
        batch_requests += len(scheduled)
        max_prefill_batch = max(max_prefill_batch, len(scheduled))
        emit(now + latency, "prefill_batch", (worker, scheduled))

    def admit(now):
        while awaiting_decode:
            req, p, pp, dp, started, prefill_end = awaiting_decode[0]
            d = ready_decode(dp)
            if d is None:
                break
            awaiting_decode.popleft()
            d.reserve(dp)
            handoff(now, req, p, pp, d, dp, started, prefill_end)
        while waiting:
            req = waiting[0]
            prompt, output = req["input"], req["output"]
            pp = p_timing.pages(prompt) + state_pages
            dp = d_timing.pages(prompt + output)
            if pp > prefill_page_limit or dp > d_timing.kv_pages:
                waiting.popleft()
                continue
            if prefill_batch_tokens is None:
                idle = [p for p in p_workers if not p.compute]
                p = next((p for p in idle if p.fits(pp)), None)
            elif async_prefill_admission:
                idle = p_workers
                p = min(
                    (w for w in p_workers if w.pages + pp <= prefill_page_limit),
                    key=lambda w: (w.slots + w.pending_prefills, w.pages),
                    default=None,
                )
            else:
                idle = p_workers
                p = min(
                    (w for w in p_workers if w.fits(pp, page_limit=prefill_page_limit)),
                    key=lambda w: (w.slots, w.pages),
                    default=None,
                )
            if p is None:
                blocked["prefill_pool"] += bool(idle)
                break
            d = ready_decode(dp) if prefill_batch_tokens is None else None
            if prefill_batch_tokens is None and d is None:
                break
            waiting.popleft()
            p.reserve(
                pp, page_limit=prefill_page_limit, active=not async_prefill_admission
            )
            hit = req.get("prefix_hit", 0)
            if prefill_batch_tokens is not None:
                work = (req, pp, dp, hit, None)
                if async_prefill_admission:
                    p.pending_prefills += 1
                load_s = req.get("prefill_host_s", 0)
                if load_s:
                    emit(now + load_s, "prefill_ready", (p, work))
                else:
                    p.prefills.append(work)
                continue
            p.compute = True
            d.reserve(dp)
            compute = (
                p_timing.prefill_seconds(prompt, hit)
                if hit
                else p_timing.prefill_seconds(prompt)
            )
            emit(
                now + compute * timing_factor + req.get("prefill_host_s", 0),
                "prefill",
                (req, p, pp, d, dp, now),
            )
        if prefill_batch_tokens is not None:
            for worker in p_workers:
                start_prefill_batch(now, worker)

    def decode(now, worker):
        if worker.compute:
            return
        while worker.received and len(worker.running) < worker.timing.shape.running:
            worker.running.append(worker.received.popleft())
        if not worker.running:
            return
        steps = min(DECODE_QUANTUM, min(r["remaining"] for r in worker.running))
        if first_token_on_decode and any(r["first"] is None for r in worker.running):
            steps = 1
        mean = sum(
            r["input"] + r["output"] - r["remaining"] for r in worker.running
        ) / len(worker.running)
        bucket = max(512, math.ceil(mean / 512) * 512)
        duration = d_timing.decode_seconds(len(worker.running), bucket) * timing_factor
        worker.compute = True
        emit(now + duration * steps, "decode", (worker, steps))

    while events:
        now, _, kind, item = heapq.heappop(events)
        if kind == "arrival":
            if replay_end is not None and now >= replay_end:
                continue
            if replay_dependencies is not None:
                item = dict(item, time=now * rate)
                release_successors(now, item["i"], "dispatch")
            waiting.append(item)
        elif kind == "prefill_ready":
            p, work = item
            p.prefills.append(work)
        elif kind == "prefill_batch":
            p, scheduled = item
            p.compute = False
            unfinished = []
            for req, pp, dp, prefix, count, started in scheduled:
                end = prefix + count
                if end == req["input"]:
                    if release_prefill_slot_on_compute:
                        p.slots -= 1
                    awaiting_decode.append((req, p, pp, dp, started, now))
                else:
                    unfinished.append((req, pp, dp, end, started))
            if vllm_prefill_priority:
                p.prefills.extendleft(reversed(unfinished))
            else:
                p.prefills.extend(unfinished)
        elif kind == "prefill":
            req, p, pp, d, dp, started = item
            p.compute = False
            handoff(now, req, p, pp, d, dp, started, now)
        elif kind == "prefill_release":
            p, pp = item
            p.pages -= pp
        elif kind == "transfer":
            req, p, pp, d, dp, started, prefill_end, state, kv = item
            if not release_prefill_slot_on_compute:
                p.release(pp)
            row = dict(
                req,
                remaining=req["output"] - int(not first_token_on_decode),
                pages=dp,
                first=None if first_token_on_decode else now,
                ttft=None if first_token_on_decode else now - req["time"] / rate,
                queue=started - req["time"] / rate,
                handoff=now - prefill_end,
                state_bytes=state,
                kv_bytes=kv,
            )
            if first_token_on_decode:
                row["transfer_end"] = now
                row["prefill_after_first_chunk_start_s"] = prefill_end - started
            if row["remaining"] == 0:
                d.release(dp)
                complete(now, row, 0)
            else:
                d.received.append(row)
                decode(now, d)
        else:
            d, steps = item
            d.compute = False
            active = []
            for row in d.running:
                if row["first"] is None:
                    row["first"] = now
                    row["ttft"] = now - row["time"] / rate
                row["remaining"] -= steps
                if row["remaining"]:
                    active.append(row)
                    continue
                d.release(row["pages"])
                tpot = (
                    (now - row["first"]) / (row["output"] - 1)
                    if row["output"] > 1
                    else 0
                )
                complete(now, row, tpot)
            d.running = active
            decode(now, d)
        admit(now)

    assert all(
        p.slots == p.pages == p.pending_prefills == 0 for p in p_workers + d_workers
    )
    measured = [r for r in completed if r["i"] >= cutoff]
    good = sum(
        r["ttft"] <= traffic["ttft"] and r["tpot"] <= traffic["tpot"] for r in measured
    )
    pass_fraction = good / (len(trace) - cutoff)
    quarter = (len(trace) - cutoff) // 4
    early = [r["queue"] for r in measured if r["i"] < cutoff + quarter]
    late = [r["queue"] for r in measured if r["i"] >= len(trace) - quarter]
    drift = median(late) - median(early) if early and late else None
    result = {
        "offered_rps": rate,
        "goodput": rate * pass_fraction,
        "observed_goodput": good / window,
        "pass_fraction": pass_fraction,
        "p95_ttft_s": p95([r["ttft"] for r in measured]),
        "p95_tpot_s": p95([r["tpot"] for r in measured]),
        "p95_admission_wait_s": p95([r["queue"] for r in measured]),
        "p95_handoff_s": p95([r["handoff"] for r in measured]),
        "p95_handoff_kda_bytes": p95([r["state_bytes"] for r in measured]),
        "p95_handoff_token_bytes": p95([r["kv_bytes"] for r in measured]),
        "dropped": len(trace) - cutoff - len(measured),
        "admission_wait_drift_s": drift,
        "p_peak_state_slots": max(p.peak_slots for p in p_workers),
        "d_peak_state_slots": max(d.peak_slots for d in d_workers),
        "p_peak_kv_pages_per_rank": max(p.peak_pages for p in p_workers),
        "d_peak_kv_pages_per_rank": max(d.peak_pages for d in d_workers),
        "blocked_admission_attempts": blocked,
        "feasible": (
            len(measured) == len(trace) - cutoff
            and pass_fraction >= 0.95
            and drift is not None
            and drift <= traffic["ttft"] / 4
        ),
    }
    if include_completions:
        result["completions"] = completed
    if prefill_batch_tokens is not None:
        result["prefill_batch_steps"] = batch_steps
        result["mean_requests_per_prefill_batch"] = batch_requests / max(1, batch_steps)
        result["max_requests_per_prefill_batch"] = max_prefill_batch
    return result


def workload_data(count, seed):
    js = """
    import { trace, workloads } from './simulator.mjs';
    const [count, seed] = process.argv.slice(1).map(Number);
    console.log(JSON.stringify(Object.entries(workloads).map(([name,w]) =>
      [name, w, trace(w,seed,count)])));
    """
    return json.loads(
        subprocess.check_output(
            ["node", "--input-type=module", "-e", js, str(count), str(seed)],
            cwd=ROOT,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=int, default=640)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--reserve-gib", type=float, default=6.0)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/k31-native-pd-search.json"
    )
    args = parser.parse_args()
    if args.requests < 20 or args.reserve_gib < 0:
        parser.error("use at least 20 requests and a nonnegative reserve")
    model = str(MODEL_CONFIG)
    p_timing = Timing(model, PREFILL, int(args.reserve_gib * 2**30))
    d_timings = [
        Timing(model, shape, int(args.reserve_gib * 2**30)) for shape in DECODE
    ]
    results = []
    best_by_case = []
    confirmation = {
        name: entries
        for name, _, entries in workload_data(args.requests, args.seed + 1)
    }
    holdout = {
        name: entries
        for name, _, entries in workload_data(args.requests, args.seed + 2)
    }
    specs = {}
    for name, traffic, trace in workload_data(args.requests, args.seed):
        label = "prefix_cold" if name == "prefix_reuse" else name
        specs[label] = {**traffic, "prefix": 0}
        for scenario, (factor, bandwidth) in SCENARIOS.items():
            candidates = []
            for d_timing in d_timings:
                for pn in range(1, NODES):

                    def score(rate):
                        primary = simulate(
                            trace,
                            traffic,
                            rate,
                            pn,
                            p_timing,
                            d_timing,
                            factor,
                            bandwidth,
                        )
                        secondary = simulate(
                            confirmation[name],
                            traffic,
                            rate,
                            pn,
                            p_timing,
                            d_timing,
                            factor,
                            bandwidth,
                        )
                        return primary | {
                            "goodput": min(primary["goodput"], secondary["goodput"]),
                            "feasible": primary["feasible"] and secondary["feasible"],
                            "confirmation": secondary,
                        }

                    rate_base = pn / (
                        p_timing.prefill_seconds(sum(traffic["input"]) // 3) * factor
                    )
                    points = [
                        score(rate_base * scale)
                        for scale in (
                            0.03,
                            0.08,
                            0.16,
                            0.30,
                            0.50,
                            0.70,
                            0.90,
                            1.15,
                            1.50,
                            2.0,
                        )
                    ]
                    rank = max(
                        (p for p in points if p["feasible"]),
                        key=lambda p: p["goodput"],
                        default=None,
                    )
                    if rank is not None:
                        higher = next(
                            (
                                p
                                for p in points
                                if p["offered_rps"] > rank["offered_rps"]
                            ),
                            None,
                        )
                        if higher is not None and not higher["feasible"]:
                            low, high = rank["offered_rps"], higher["offered_rps"]
                            for _ in range(3):
                                mid = (low + high) / 2
                                point = score(mid)
                                points.append(point)
                                if point["feasible"]:
                                    low = mid
                                    if point["goodput"] > rank["goodput"]:
                                        rank = point
                                else:
                                    high = mid
                    points.sort(key=lambda point: point["offered_rps"])
                    shape = d_timing.shape
                    row = dict(
                        workload=label,
                        scenario=scenario,
                        p=pn,
                        d=NODES - pn,
                        dcp=shape.dcp,
                        ep=shape.ep,
                        best=rank,
                        points=points,
                    )
                    results.append(row)
                    if rank is not None:
                        candidates.append((row, d_timing))
            if candidates:
                row, timing = max(
                    candidates, key=lambda pair: pair[0]["best"]["goodput"]
                )
                rerun = simulate(
                    holdout[name],
                    traffic,
                    row["best"]["offered_rps"],
                    row["p"],
                    p_timing,
                    timing,
                    factor,
                    bandwidth,
                )
                best_by_case.append(
                    {key: value for key, value in row.items() if key != "points"}
                    | {"holdout": rerun}
                )
            print(f"{name}/{scenario} complete", file=sys.stderr)
    capacities = [
        dict(
            role=t.shape.role,
            dcp=t.shape.dcp,
            ep=t.shape.ep,
            weights_bytes=t.weights_bytes,
            state_bytes_per_rank=t.state_bytes,
            kv_bytes_per_token_before_dcp=t.token_bytes,
            state_slots=t.state_slots,
            kv_pages_per_rank=t.kv_pages,
        )
        for t in [p_timing, *d_timings]
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            dict(
                timing="AISim native SOL multiplied by scenario factor",
                scenarios={
                    k: {"latency_multiplier": v[0], "effective_link_GBps": v[1]}
                    for k, v in SCENARIOS.items()
                },
                nodes=NODES,
                gpus_per_node=RANKS,
                page_tokens=PAGE,
                prefill_chunk_tokens=PREFILL_CHUNK,
                decode_quantum=DECODE_QUANTUM,
                requests=args.requests,
                seed=args.seed,
                confirmation_seed=args.seed + 1,
                holdout_seed=args.seed + 2,
                reserve_gib=args.reserve_gib,
                cache_strategy="cold",
                sources=REFERENCES,
                workloads=specs,
                capacities=capacities,
                best_by_case=best_by_case,
                results=results,
            ),
            indent=2,
        )
        + "\n"
    )
    with args.output.with_suffix(".csv").open("w", newline="") as handle:
        keys = ["workload", "scenario", "p", "d", "dcp", "ep"]
        measures = [
            "offered_rps",
            "goodput",
            "pass_fraction",
            "p95_ttft_s",
            "p95_tpot_s",
            "p95_handoff_s",
        ]
        writer = csv.writer(handle)
        writer.writerow(keys + measures)
        for row in results:
            if row["best"] is not None:
                writer.writerow(
                    [row[k] for k in keys] + [row["best"][k] for k in measures]
                )


if __name__ == "__main__":
    main()
