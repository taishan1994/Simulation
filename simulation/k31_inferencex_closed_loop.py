"""Replay recorded AgentX sessions with turn and lane completion feedback."""

import argparse
import bisect
import heapq
import json
from collections import defaultdict
from itertools import pairwise

from k31_inferencex_check import (
    POINTS,
    RAW_CACHE,
    ROOT,
    fit_prefill_time_scale,
    metrics,
    percentile,
    read_json,
)
from k31_vllm_search import (
    DECODE,
    PREFILL,
    SCENARIOS,
    VllmTiming,
    make_request,
    simulate,
)

SESSION_LIMITS = {"c264": 264, "c660": 660}


def recorded_rows(point, replay, profile_offset):
    result_id = POINTS[point][0]
    raw = read_json(RAW_CACHE / f"{result_id}.json.gz")["requests"]
    valid = sorted(
        (
            r
            for r in raw
            if r["phase"] == "profiling"
            and not r["cancelled"]
            and r["isl"]
            and r["osl"]
        ),
        key=lambda r: r["start"],
    )
    origin = valid[0]["start"] + round(profile_offset * 1e9)
    rows = valid[: len(replay)]
    for req, observed in zip(rows, replay, strict=True):
        if (req["isl"], req["osl"]) != (observed["input"], observed["output"]) or abs(
            (req["start"] - origin) / 1e9 - observed["time"]
        ) > 1e-8:
            raise ValueError("recorded profile rows and simulation inputs differ")
    return rows


def dependency_plan(rows, concurrency, *, include_lane_assignments=False):
    """Infer dependencies from the public session, branch and timing fields."""
    sessions = defaultdict(list)
    for i, row in enumerate(rows):
        sessions[row["ri"]].append(i)

    edges = {}
    lane_heap = []
    lanes = 0
    recycled = 0
    dispatch_edges = completion_edges = 0
    lane_by_session = {}

    for turns in sessions.values():
        first = turns[0]
        branches = defaultdict(list)
        for i in turns:
            branches[rows[i]["cid"]].append(i)
        by_turn = sorted(
            (i for i in turns if rows[i]["srcKind"] == "weka_main"),
            key=lambda i: rows[i]["srcOuter"],
        )
        parent_outer = [rows[i]["srcOuter"] for i in by_turn]
        deps = defaultdict(set)
        for branch in branches.values():
            for prev, current in pairwise(branch):
                milestone = (
                    "complete"
                    if rows[prev]["end"] <= rows[current]["start"]
                    else "dispatch"
                )
                deps[current].add((prev, milestone))
            child, last = branch[0], branch[-1]
            if rows[child]["srcKind"] == "weka_main":
                continue
            outer = rows[child]["srcOuter"]
            if outer is None:
                continue
            preceding_index = bisect.bisect_left(parent_outer, outer) - 1
            if preceding_index >= 0:
                parent = by_turn[preceding_index]
                if parent < child:
                    deps[child].add((parent, "dispatch"))
            join = next(
                (
                    i
                    for i in by_turn[preceding_index + 1 :]
                    if rows[i]["srcOuter"] > outer
                    and rows[i]["start"] >= rows[last]["end"]
                    and last < i
                ),
                None,
            )
            if join is not None:
                deps[join].add((last, "complete"))

        # The timeline has no lane ID. Fit interval-compatible lanes using
        # full-tree lifetime, taking the most recently freed lane first.
        start = rows[first]["start"]
        ready = []
        while lane_heap and lane_heap[0][0] <= start:
            ready.append(heapq.heappop(lane_heap))
        if ready:
            _, lane, previous_tails = ready.pop()
            deps[first].update((i, "complete") for i in previous_tails)
            recycled += 1
        else:
            lane = lanes
            lanes += 1
        for available in ready:
            heapq.heappush(lane_heap, available)
        lane_by_session[rows[first]["ri"]] = lane
        tails = tuple(branch[-1] for branch in branches.values())
        end = max(rows[i]["end"] for i in turns)
        if max(rows[i]["end"] for i in tails) < end:
            tails += (max(turns, key=lambda i: rows[i]["end"]),)
        heapq.heappush(lane_heap, (end, lane, tails))

        for i in turns:
            parents = deps[i]
            if not parents and i != first:
                parents.add((first, "dispatch"))
            if not parents:
                continue
            timestamps = [
                rows[p]["end" if event == "complete" else "start"]
                for p, event in parents
            ]
            if any(p >= i for p, _ in parents) or max(timestamps) > rows[i]["start"]:
                raise ValueError("AgentX reconstruction contains a non-causal edge")
            delay = (rows[i]["start"] - max(timestamps)) / 1e9
            edges[i] = [(p, event, delay) for p, event in sorted(parents)]
            dispatch_edges += sum(event == "dispatch" for _, event in parents)
            completion_edges += sum(event == "complete" for _, event in parents)

    if lanes > concurrency:
        raise ValueError(
            f"recorded intervals require {lanes} lanes, expected at most {concurrency}"
        )
    summary = {
        "session_limit": concurrency,
        "observed_lanes": lanes,
        "recorded_trees": len(sessions),
        "recycled_lanes": recycled,
        "dispatch_edges": dispatch_edges,
        "completion_edges": completion_edges,
    }
    if include_lane_assignments:
        summary["lane_by_session"] = lane_by_session
    return edges, summary


def simulated_session_peak(completions, recorded):
    lifetimes = {}
    for row in completions:
        session = recorded[row["i"]]["ri"]
        start, stop = lifetimes.get(session, (float("inf"), 0))
        lifetimes[session] = min(start, row["time"]), max(stop, row["finish"])
    events = sorted(
        (time, delta)
        for start, end in lifetimes.values()
        for time, delta in ((start, 1), (end, -1))
    )
    active = peak = 0
    for _, delta in events:
        active += delta
        peak = max(peak, active)
    return peak, len(lifetimes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vllm-prefill-priority",
        action="store_true",
        help="schedule in-progress prefills first and uncap a solitary chunk",
    )
    parser.add_argument(
        "--separate-prefill-slots",
        action="store_true",
        help="free the scheduler slot at compute completion while retaining KV for NIXL",
    )
    parser.add_argument(
        "--async-prefill-admission",
        action="store_true",
        help="keep KV loading in the waiting stage and acquire a GPU slot for the first chunk",
    )
    parser.add_argument(
        "--refit-prefill",
        action="store_true",
        help="fit the changed Prefill schedule on the original c264 training windows",
    )
    args = parser.parse_args()
    if args.async_prefill_admission and not (
        args.separate_prefill_slots and args.vllm_prefill_priority
    ):
        parser.error(
            "--async-prefill-admission requires the other two vLLM scheduler flags"
        )
    prior = read_json(ROOT / "results/k31-inferencex-ttft-audit.json")
    calibration = read_json(ROOT / "results/k31-inferencex-corrected.json")
    replay = read_json(RAW_CACHE / "replay-source-mapped.json.gz")
    cache_model = calibration["cache_calibration"]
    scheduler_options = {
        "vllm_prefill_priority": args.vllm_prefill_priority,
        "release_prefill_slot_on_compute": args.separate_prefill_slots,
        "async_prefill_admission": args.async_prefill_admission,
    }
    if args.refit_prefill:
        cache_model.update(
            fit_prefill_time_scale(
                replay,
                cache_model,
                calibration["prefill_batch_tokens"],
                scheduler_options=scheduler_options | {"first_token_on_decode": True},
            )
        )
    p, d = VllmTiming(PREFILL[0]), VllmTiming(DECODE[0], draft_tokens=4)
    factor, bandwidth, _, _ = SCENARIOS["optimistic"]
    d.acceptance = 3.46
    audits = []
    for point, data in replay["points"].items():
        recorded = recorded_rows(
            point, data, replay["profile_offset_s"] - replay["warmup_s"]
        )
        edges, dag = dependency_plan(recorded, SESSION_LIMITS[point])
        _, pn, dn, _, _ = POINTS[point]
        comparable = next(
            r for r in prior["same_window_comparison"] if r["point"] == point
        )
        start, duration = (
            comparable["evaluation_start_s"],
            comparable["evaluation_duration_s"],
        )
        stop = start + duration
        requests = [
            make_request(
                i,
                r["time"],
                r["input"],
                r["output"],
                r["mapped_potential"],
                1.0,
                prefix_unit=1408,
                uncached_scale=cache_model["uncached_scale"],
            )
            for i, r in enumerate(data)
        ]
        result = simulate(
            requests,
            {"ttft": 10, "tpot": 0.05},
            1,
            pn,
            p,
            d,
            factor,
            bandwidth,
            d_count=dn,
            include_completions=True,
            first_token_on_decode=True,
            prefill_batch_tokens=calibration["prefill_batch_tokens"],
            prefill_batch_time_scale=cache_model["prefill_time_scale"],
            replay_dependencies=edges,
            replay_end=stop,
            **scheduler_options,
        )
        completed = [
            r | {"finish": r["first"] + r["tpot"] * (r["output"] - 1)}
            for r in result["completions"]
        ]
        peak_lanes, replayed_trees = simulated_session_peak(completed, recorded)
        if peak_lanes > SESSION_LIMITS[point]:
            raise ValueError(f"{point} simulated {peak_lanes} concurrent sessions")
        dag["simulated_peak_lanes"] = peak_lanes
        dag["simulated_trees_with_dispatches"] = replayed_trees
        dag["dispatched_requests_including_warmup"] = len(completed)
        closed = metrics(completed, start, duration, 8 * (pn + dn))
        closed["cohort_p90_admission_wait_s"] = percentile(
            (r["queue"] for r in completed if start <= r["time"] < stop), 0.90
        )
        cohort = [r for r in completed if start <= r["time"] < stop]
        for key, get_value in {
            "prefill_execution": lambda r: r["prefill_after_first_chunk_start_s"],
            "handoff": lambda r: r["handoff"],
            "decode_first_token": lambda r: r["first"] - r["transfer_end"],
        }.items():
            closed[f"cohort_p90_{key}_s"] = percentile(
                (get_value(r) for r in cohort), 0.90
            )
        closed["blocked_admission_attempts"] = result["blocked_admission_attempts"]
        closed["prefill_peak_state_slots"] = result["p_peak_state_slots"]
        closed["prefill_peak_kv_pages"] = result["p_peak_kv_pages_per_rank"]
        closed["mean_requests_per_prefill_batch"] = result[
            "mean_requests_per_prefill_batch"
        ]
        row = {
            "point": point,
            "dag": dag,
            "measurement_start_s": start,
            "measurement_s": duration,
            "measured": comparable["measured_on_same_arrivals"],
            "old_open_loop": comparable["simulated"]["batched_calibrated_prefill"],
            "closed_loop": closed,
        }
        print(point, dag, closed, flush=True)
        audits.append(row)
    dest = (
        ROOT
        / "results"
        / (
            "k31-inferencex-vllm-ttft-refit.json"
            if args.refit_prefill
            else "k31-inferencex-vllm-async-admission.json"
            if args.async_prefill_admission
            else "k31-inferencex-vllm-admission.json"
            if args.separate_prefill_slots
            else "k31-inferencex-vllm-scheduler.json"
            if args.vllm_prefill_priority
            else "k31-inferencex-closed-loop.json"
        )
    )
    dest.write_text(
        json.dumps(
            {
                "method": "Recorded replay-instance IDs and branches; inferred causal edges and lane assignment. Dispatch stops at the profiling boundary; in-flight work drains.",
                "scope": "Recorded finite trees and inferred joins; no reconstruction of unrecorded future turns or client/network overhead.",
                "vllm_prefill_priority": args.vllm_prefill_priority,
                "separate_prefill_slots": args.separate_prefill_slots,
                "async_prefill_admission": args.async_prefill_admission,
                "prefill_calibration": cache_model if args.refit_prefill else None,
                "points": audits,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
