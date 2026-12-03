"""Sweep Kimi K3.1 Pro P/D topologies using calibrated closed-loop AgentX replay."""

import argparse
import csv
import json
import multiprocessing
import random
from concurrent.futures import ProcessPoolExecutor, as_completed

from k31_inferencex_check import ROOT, percentile, read_json
from k31_inferencex_closed_loop import dependency_plan
from k31_vllm_search import (
    DECODE,
    NODE_GPUS,
    PREFILL,
    SCENARIOS,
    VllmTiming,
    make_request,
    simulate,
)

LIMITS = {"ttft": 10.0, "tpot": 0.05}
PROFILE = ROOT / "results/k31-inferencex-vllm-ttft-refit.json"
REPLAY = ROOT / "data/agentx-c660.json.gz"
DEFAULT_LEVELS = (64, 128, 192, 264, 384, 512, 660)
FOUR_NODE_LEVELS = (32, 64, 96, 128, 160, 192, 224, 264, 300, 340, 384, 448)
WORKLOADS = CALIBRATION = CONFIRMATION_WORKLOADS = None


def shape_grid(nodes):
    for p in PREFILL:
        for d in DECODE:
            for pn in range(nodes - 1, 0, -1):
                dn, remainder = divmod(nodes - pn, d.nodes)
                if not remainder:
                    yield p, d, pn, dn


def prepare_workloads(levels, profiles, *, seed=20261128):
    fixture = read_json(REPLAY)
    if fixture["schema"] != 1:
        raise ValueError("unsupported AgentX replay fixture schema")
    recorded = [
        {
            "start": start,
            "end": end,
            "ri": session,
            "cid": branch,
            "srcKind": "weka_main" if main else "subagent",
            "srcOuter": turn,
            "input": input_tokens,
            "output": output_tokens,
            "mapped_potential": reusable_prefix,
        }
        for (
            start, end, session, branch, main, turn,
            input_tokens, output_tokens, reusable_prefix,
        ) in fixture["rows"]
    ]
    all_edges, dag = dependency_plan(recorded, 660, include_lane_assignments=True)
    by_session = dag["lane_by_session"]
    lanes = list(range(dag["observed_lanes"]))
    random.Random(seed).shuffle(lanes)
    prepared = []
    for size in levels:
        selected = set(lanes[:size])
        keep = [
            i for i, row in enumerate(recorded) if by_session[row["ri"]] in selected
        ]
        remap = {i: index for index, i in enumerate(keep)}
        trace = [
            make_request(
                j,
                recorded[i]["start"] / 1e9,
                recorded[i]["input"],
                recorded[i]["output"],
                recorded[i]["mapped_potential"],
                1.0,
                prefix_unit=1408,
                uncached_scale=profiles["uncached_scale"],
            )
            for j, i in enumerate(keep)
        ]
        edges = {
            remap[i]: [
                (remap[parent], milestone, delay)
                for parent, milestone, delay in all_edges[i]
            ]
            for i in keep
            if i in all_edges
        }
        prepared.append((size, trace, edges))
    return prepared


def within_slo(row):
    return row["ttft"] <= LIMITS["ttft"] and row["tpot"] <= LIMITS["tpot"]


def summarize(completions, first, last, gpus):
    launched = [r for r in completions if first <= r["time"] < last]
    finished = [r for r in completions if first <= r["finish"] < last]
    passed = sum(within_slo(r) for r in launched)
    duration = last - first
    input_tokens = sum(r["input"] for r in finished)
    cached_tokens = sum(r["prefix_hit"] for r in finished)
    output_tokens = sum(r["output"] for r in finished)
    return {
        "launched": len(launched),
        "completed": len(finished),
        "fraction_met": passed / len(launched) if launched else 0,
        "requests_per_s": len(finished) / duration,
        "goodput": sum(within_slo(r) for r in finished) / duration,
        "input_tokens_per_s": input_tokens / duration,
        "cached_prefix_tokens_per_s": cached_tokens / duration,
        "uncached_prefill_tokens_per_s": (input_tokens - cached_tokens) / duration,
        "output_tokens_per_s": output_tokens / duration,
        "total_tokens_per_s_per_gpu": (input_tokens + output_tokens) / duration / gpus,
        "p90_ttft_s": percentile((r["ttft"] for r in launched), 0.90),
        "p95_ttft_s": percentile((r["ttft"] for r in launched), 0.95),
        "p95_tpot_ms": percentile((r["tpot"] * 1000 for r in launched), 0.95),
        "p90_admission_s": percentile((r["queue"] for r in launched), 0.90),
    }


def configure_workers(workloads, calibration, confirmation=None):
    global WORKLOADS, CALIBRATION, CONFIRMATION_WORKLOADS
    WORKLOADS, CALIBRATION = workloads, calibration
    CONFIRMATION_WORKLOADS = confirmation


def run_shape(item, start, duration, selected_levels=None):
    index, (p_shape, d_shape, pn, dn) = item
    gpus = pn * p_shape.tp + dn * d_shape.tp
    p = VllmTiming(p_shape)
    d = VllmTiming(d_shape, draft_tokens=4)
    d.acceptance = 3.46
    factor, bandwidth, _, _ = SCENARIOS["optimistic"]
    stop = start + duration
    midpoint = start + duration / 2
    points = []
    for sessions, trace, edges in WORKLOADS:
        if selected_levels is not None and sessions not in selected_levels:
            continue
        data = simulate(
            trace,
            LIMITS,
            1,
            pn,
            p,
            d,
            factor,
            bandwidth,
            d_count=dn,
            include_completions=True,
            first_token_on_decode=True,
            prefill_batch_tokens=16_384,
            prefill_batch_time_scale=CALIBRATION["prefill_time_scale"],
            replay_dependencies=edges,
            replay_end=stop,
            vllm_prefill_priority=True,
            release_prefill_slot_on_compute=True,
        )
        completed = [
            r | {"finish": r["first"] + r["tpot"] * (r["output"] - 1)}
            for r in data["completions"]
        ]
        whole = summarize(completed, start, stop, gpus)
        halves = [
            summarize(completed, a, b, gpus)
            for a, b in ((start, midpoint), (midpoint, stop))
        ]
        points.append(
            whole
            | {
                "sessions": sessions,
                "half_pass_fractions": [s["fraction_met"] for s in halves],
                "half_min_goodput": min(s["goodput"] for s in halves),
                "passes": min(s["fraction_met"] for s in halves) >= 0.95,
                "decode_peak_slots": data["d_peak_state_slots"],
                "prefill_peak_slots": data["p_peak_state_slots"],
            }
        )
    return {
        "id": f"T{index:02d}",
        "prefill_shape": p_shape.name,
        "decode_shape": d_shape.name,
        "p_workers": pn,
        "d_workers": dn,
        "p_nodes": pn,
        "d_nodes": dn * d_shape.nodes,
        "p_tp": p_shape.tp,
        "p_dcp": p_shape.dcp,
        "p_ep": p_shape.ep,
        "p_pp": 1,
        "d_tp": d_shape.tp,
        "d_dcp": d_shape.dcp,
        "d_ep": d_shape.ep,
        "d_pp": 1,
        "experimental": d_shape.nodes > 1,
        "points": points,
    }


def rank_point(point):
    return point["half_min_goodput"], point["fraction_met"], -point["p95_ttft_s"]


def best_points(row):
    return sorted(
        (p for p in row["points"] if p["passes"]), key=rank_point, reverse=True
    )


def run_confirmation(item, first, second, duration, levels):
    global WORKLOADS
    initial = run_shape(item, first, duration, levels)
    original = WORKLOADS
    try:
        WORKLOADS = CONFIRMATION_WORKLOADS
        repeat = run_shape(item, second, duration, levels)
    finally:
        WORKLOADS = original
    comparisons = []
    for a, b in zip(initial["points"], repeat["points"], strict=True):
        if a["sessions"] != b["sessions"]:
            raise ValueError("confirmation levels differ")
        comparisons.append(
            {
                "sessions": a["sessions"],
                "primary": a,
                "confirmation": b,
                "passes_both": a["passes"] and b["passes"],
                "min_goodput": min(a["half_min_goodput"], b["half_min_goodput"]),
            }
        )
    best = max(
        (point for point in comparisons if point["passes_both"]),
        key=lambda point: point["min_goodput"],
        default=None,
    )
    return {k: v for k, v in initial.items() if k != "points"} | {
        "points": comparisons,
        "best_both": best,
    }


def confirm_existing(jobs, nodes, result):
    original = read_json(result.with_suffix(".json"))
    calibration = read_json(PROFILE)["prefill_calibration"]
    coarse = original["session_levels"]
    first = original["warmup_s"]
    duration = original["duration_s"]
    second = first + duration
    candidates = list(enumerate(shape_grid(nodes), 1))
    eligible = sorted(
        (
            r
            for r in original["rows"]
            if r["best"] and (nodes == 4 or not r["experimental"])
        ),
        key=lambda r: rank_point(r["best"]),
        reverse=True,
    )
    if not eligible:
        raise ValueError("no topology passed the coarse sweep")

    # Refine every feasible four-node topology and the eight-node shortlist.
    candidate_ids = {
        row["id"] for row in (eligible if nodes == 4 else eligible[:6])
    } | {
        f"T{index:02d}"
        for index, (p, d, pn, _) in candidates
        if p == PREFILL[0] and d == DECODE[0] and (nodes == 4 or 3 <= pn <= 5)
    }
    cases = []
    for row in eligible:
        if row["id"] not in candidate_ids:
            continue
        anchor = row["best"]["sessions"]
        idx = coarse.index(anchor)
        lower = coarse[max(0, idx - 1)]
        upper = coarse[min(len(coarse) - 1, idx + 1)]
        levels = {
            anchor,
            round((lower + anchor) / 2),
            lower,
            *(round(anchor + (upper - anchor) * part / 4) for part in range(1, 5)),
        }
        if nodes == 4 and row["p_workers"] == row["d_workers"] == 2:
            levels.update(range(max(lower, anchor - 8), min(upper, anchor + 8) + 1, 2))
        cases.append((candidates[int(row["id"][1:]) - 1], sorted(levels)))

    all_levels = sorted({n for _, levels in cases for n in levels})
    primary = prepare_workloads(all_levels, calibration)
    auxiliary = prepare_workloads(all_levels, calibration, seed=20261129)
    ctx = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(
        min(jobs, len(cases)),
        mp_context=ctx,
        initializer=configure_workers,
        initargs=(primary, calibration, auxiliary),
    ) as pool:
        futures = {
            pool.submit(run_confirmation, item, first, second, duration, levels): item[
                0
            ]
            for item, levels in cases
        }
        confirmed = []
        for future in as_completed(futures):
            row = future.result()
            confirmed.append(row)
            best = row["best_both"]
            print(
                "confirmed",
                row["id"],
                None if not best else (best["sessions"], round(best["min_goodput"], 3)),
                flush=True,
            )

    confirmed.sort(
        key=lambda row: (
            -(row["best_both"] or {}).get("min_goodput", 0),
            row["id"],
        )
    )
    dest = result.with_name(result.name + "-confirmed")
    dest.with_suffix(".json").write_text(
        json.dumps(
            {
                "primary_window_s": [first, second],
                "confirmation_window_s": [second, second + duration],
                "lane_seeds": [20261128, 20261129],
                "thresholds": LIMITS,
                "joint_fraction_required_in_every_half": 0.95,
                "rows": confirmed,
            },
            indent=2,
        )
        + "\n"
    )
    with dest.with_suffix(".csv").open("w", newline="") as stream:
        keys = [
            "id",
            "p_nodes",
            "d_nodes",
            "p_tp",
            "p_dcp",
            "p_ep",
            "d_tp",
            "d_dcp",
            "d_ep",
        ]
        writer = csv.writer(stream)
        writer.writerow(
            keys
            + [
                "sessions",
                "min_goodput",
                "primary_goodput",
                "confirmation_goodput",
                "primary_requests_per_s",
                "confirmation_requests_per_s",
                "primary_input_tokens_per_s",
                "confirmation_input_tokens_per_s",
                "primary_uncached_prefill_tokens_per_s",
                "confirmation_uncached_prefill_tokens_per_s",
                "primary_output_tokens_per_s",
                "confirmation_output_tokens_per_s",
                "primary_p95_ttft_s",
                "confirmation_p95_ttft_s",
                "primary_p95_tpot_ms",
                "confirmation_p95_tpot_ms",
                "primary_fraction_met",
                "confirmation_fraction_met",
            ]
        )
        for row in confirmed:
            best = row["best_both"] or {}
            a, b = best.get("primary", {}), best.get("confirmation", {})
            writer.writerow(
                [row[k] for k in keys]
                + [best.get("sessions"), best.get("min_goodput")]
                + [
                    v.get(k)
                    for k in (
                        "goodput",
                        "requests_per_s",
                        "input_tokens_per_s",
                        "uncached_prefill_tokens_per_s",
                        "output_tokens_per_s",
                        "p95_ttft_s",
                        "p95_tpot_ms",
                        "fraction_met",
                    )
                    for v in (a, b)
                ]
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", choices=(4, 8), type=int, default=8)
    parser.add_argument("--levels", nargs="+", type=int)
    parser.add_argument("--warmup", type=float, default=600)
    parser.add_argument("--duration", type=float, default=600)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--confirm-existing", action="store_true")
    args = parser.parse_args()
    result = ROOT / f"results/k31-vllm-{args.nodes}node-closed-loop"
    if args.confirm_existing:
        if args.jobs < 1:
            parser.error("use at least one worker process")
        confirm_existing(args.jobs, args.nodes, result)
        return
    default_levels = FOUR_NODE_LEVELS if args.nodes == 4 else DEFAULT_LEVELS
    levels = sorted(set(args.levels or default_levels))
    if not all(0 < n <= 660 for n in levels) or args.warmup < 300 or args.duration <= 0:
        parser.error("use 1–660 sessions, at least 300 s warmup, and a positive window")
    if args.jobs < 1 or args.warmup + args.duration > 3400:
        parser.error("use at least one worker process and end the window before 3400 s")

    profile = read_json(PROFILE)
    calibration = profile["prefill_calibration"]
    workloads = prepare_workloads(levels, calibration)
    candidates = list(enumerate(shape_grid(args.nodes), 1))
    ctx = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(
        args.jobs,
        mp_context=ctx,
        initializer=configure_workers,
        initargs=(workloads, calibration),
    ) as pool:
        futures = {
            pool.submit(run_shape, item, args.warmup, args.duration): item[0]
            for item in candidates
        }
        rows = []
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            best = next(iter(best_points(row)), None)
            print(
                row["id"],
                None if best is None else (best["sessions"], round(best["goodput"], 3)),
                flush=True,
            )
    rows.sort(key=lambda row: row["id"])
    for row in rows:
        row["best"] = next(iter(best_points(row)), None)

    # A second lane selection at the chosen load tests whether the shortlist
    # survives changing the set of replayed sessions. Keep the first sweep intact.
    ranked = sorted(
        (r for r in rows if r["best"] and not r["experimental"]),
        key=lambda r: rank_point(r["best"]),
        reverse=True,
    )
    finalists = ranked[:6]
    if finalists:
        holdout_levels = sorted({r["best"]["sessions"] for r in finalists})
        holdout = prepare_workloads(holdout_levels, calibration, seed=20261129)
        with ProcessPoolExecutor(
            min(args.jobs, len(finalists)),
            mp_context=ctx,
            initializer=configure_workers,
            initargs=(holdout, calibration),
        ) as pool:
            checks = {
                pool.submit(
                    run_shape,
                    candidates[int(r["id"][1:]) - 1],
                    args.warmup,
                    args.duration,
                    [r["best"]["sessions"]],
                ): r
                for r in finalists
            }
            for future in as_completed(checks):
                row = checks[future]
                row["lane_seed_check"] = future.result()["points"][0]
                print(
                    "second lane seed",
                    row["id"],
                    row["lane_seed_check"]["passes"],
                    flush=True,
                )

    result.with_suffix(".json").write_text(
        json.dumps(
            {
                "nodes": args.nodes,
                "gpus_per_node": NODE_GPUS,
                "thresholds": LIMITS,
                "joint_slo_fraction_each_half": 0.95,
                "session_levels": levels,
                "warmup_s": args.warmup,
                "duration_s": args.duration,
                "calibration": PROFILE.name,
                "workload": "Finite InferenceX c660 recorded session lanes; common nested subsets, session feedback and inferred joins.",
                "historical_vllm_recipe": {
                    "draft_tokens": 4,
                    "acceptance": 3.46,
                    "prefix_unit": 1408,
                },
                "prefill_time_scale": calibration["prefill_time_scale"],
                "lane_seed": 20261128,
                "secondary_lane_seed": 20261129,
                "rows": rows,
            },
            indent=2,
        )
        + "\n"
    )
    metadata = [
        "id",
        "p_workers",
        "p_nodes",
        "p_tp",
        "p_dcp",
        "p_ep",
        "p_pp",
        "d_workers",
        "d_nodes",
        "d_tp",
        "d_dcp",
        "d_ep",
        "d_pp",
        "experimental",
    ]
    fields = [
        "sessions",
        "passes",
        "fraction_met",
        "requests_per_s",
        "goodput",
        "half_min_goodput",
        "p90_ttft_s",
        "p95_ttft_s",
        "p95_tpot_ms",
        "p90_admission_s",
        "input_tokens_per_s",
        "cached_prefix_tokens_per_s",
        "uncached_prefill_tokens_per_s",
        "output_tokens_per_s",
        "total_tokens_per_s_per_gpu",
    ]
    with result.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(metadata + fields)
        for row in rows:
            for point in row["points"]:
                writer.writerow([row[k] for k in metadata] + [point[k] for k in fields])
    with (
        result.with_name(result.name + "-ranking")
        .with_suffix(".csv")
        .open("w", newline="") as stream
    ):
        writer = csv.writer(stream)
        writer.writerow(metadata + fields + ["second_seed_pass", "second_seed_goodput"])
        ordered = ranked + [r for r in rows if r not in ranked]
        for row in ordered:
            best, second = row["best"] or {}, row.get("lane_seed_check", {})
            writer.writerow(
                [row[k] for k in metadata]
                + [best.get(k) for k in fields]
                + [second.get("passes"), second.get("goodput")]
            )


if __name__ == "__main__":
    main()
