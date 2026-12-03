"""Compare the current CPU timing model with InferenceX request timelines."""

import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

from k31_vllm_search import (
    DECODE,
    PREFILL,
    PREFILL_BATCH_TOKENS,
    PREFIX_UNIT,
    ROOT,
    SCENARIOS,
    TRACE_URL,
    UPSTREAM,
    VllmTiming,
    make_request,
    simulate,
)

POINTS = {
    "c264": (448207, 2, 3, 5.11678, 30755.23342),
    "c660": (448208, 4, 5, 8.81625, 36598.3004),
}
NEWER = {"c264": (3.99245, 32179.64055), "c640": (7.74488, 37816.9557)}
INFERENCE_X = "https://inferencex.semianalysis.com/api/v1"
RAW_CACHE = UPSTREAM / "inferencex-44024134778"


def read_json(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if raw.startswith(b"\x1f\x8b") else raw)


def prefix_geometry(row, targets):
    root = {}
    requests = []
    for outer, req in enumerate(row["requests"]):
        if req.get("type") == "subagent":
            requests.extend(
                (req["t"] + child["t"], (outer, inner), child)
                for inner, child in enumerate(req.get("requests", []))
            )
        else:
            requests.append((req["t"], (outer, None), req))
    for _, key, req in sorted(requests, key=lambda entry: entry[0]):
        branch = root
        matches = 0
        hashes = req.get("hash_ids") or []
        for block in hashes:
            if block not in branch:
                break
            branch = branch[block]
            matches += 1
        for block in hashes[matches:]:
            branch = branch.setdefault(block, {})
        if key in targets:
            yield key, (matches * row["block_size"], req["in"])


def load_prefixes(paths, targets):
    prefixes = {}
    seen = set()
    for path in paths:
        with path.open("rb") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except (ValueError, UnicodeError):
                    continue
                ident = row.get("id")
                if ident not in targets or ident in seen:
                    continue
                seen.add(ident)
                for key, value in prefix_geometry(row, targets[ident]):
                    prefixes[ident, *key] = value
    return prefixes


def source_key(req):
    return req.get("srcTrace"), req.get("srcOuter"), req.get("srcInner")


def prepare(warm_seconds, window_seconds, offset, source):
    hardware = {}
    all_targets = defaultdict(set)
    for label, (result_id, _, _, _, _) in POINTS.items():
        data = read_json(RAW_CACHE / f"{result_id}.json.gz")
        profile = sorted(
            (
                r
                for r in data["requests"]
                if r["phase"] == "profiling"
                and not r["cancelled"]
                and r["isl"]
                and r["osl"]
            ),
            key=lambda r: r["start"],
        )
        start = profile[0]["start"] + int(offset * 1e9)
        end = start + int(window_seconds * 1e9)
        warm = start - int(warm_seconds * 1e9)
        if warm < profile[0]["start"] or end > profile[-1]["start"]:
            raise ValueError("comparison window must fit inside the profiling phase")
        hardware[label] = (start, end, warm, profile)
        for row in profile:
            if warm <= row["start"] < end:
                ident, outer, inner = source_key(row)
                all_targets[ident].add((outer, inner))

    paths = ([source] if source else []) + sorted(
        (UPSTREAM / "agentx-ranges").glob("*.jsonl")
    )
    prefixes = load_prefixes(paths, all_targets)
    series = {}
    for label, (start, end, warm, profile) in hardware.items():
        previous = {}
        replay = []
        for row in profile:
            if row["start"] >= end:
                break
            key = row["cid"]
            prompt, output = row["isl"], row["osl"]
            prior = previous.get(key)
            previous[key] = (prompt, output)
            if row["start"] < warm:
                continue
            source = prefixes.get(source_key(row))
            matched = source is not None and abs(source[1] - prompt) <= 512
            # If the public trace slot cannot be joined, the preceding turn's
            # token count approximates the potential reusable prefix length.
            potential = source[0] if matched else sum(prior) if prior else 0
            # Replayed prompts can be expanded to their target length. Their
            # source trace still identifies the uncached suffix, even when
            # the source token count is different from the served token count.
            mapped = potential
            if not matched and source is not None and source[0] > 0:
                mapped = max(mapped, prompt - (source[1] - source[0]))
            replay.append(
                {
                    "time": (row["start"] - warm) / 1e9,
                    "input": prompt,
                    "output": output,
                    "potential": max(0, min(prompt - 1, potential)),
                    "mapped_potential": max(0, min(prompt - 1, mapped)),
                    "matched_hash": matched,
                    "hardware_end": (row["end"] - warm) / 1e9,
                    "hardware_ttft_s": row["ttftMs"] / 1000
                    if row["ttftMs"] is not None
                    else None,
                    "hardware_tpot_s": row["tpotMs"] / 1000
                    if row["tpotMs"] is not None
                    else None,
                }
            )
        series[label] = replay
    return {
        "trace_source": TRACE_URL,
        "profile_offset_s": offset,
        "warmup_s": warm_seconds,
        "measurement_s": window_seconds,
        "points": series,
    }


def percentile(values, fraction):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    index = fraction * (len(values) - 1)
    floor = math.floor(index)
    return values[floor] + (values[math.ceil(index)] - values[floor]) * (index - floor)


def metrics(rows, warm, duration, gpus):
    end = warm + duration
    launched = [r for r in rows if warm <= r["time"] < end]
    completed = [r for r in rows if warm <= r["finish"] < end]
    return {
        "requests_launched": len(launched),
        "requests_completed": len(completed),
        "launched_cohort_completed_before_end": sum(
            r["finish"] < end for r in launched
        ),
        "requests_per_s": len(completed) / duration,
        "total_tokens_per_s_per_gpu": sum(r["input"] + r["output"] for r in completed)
        / duration
        / gpus,
        "output_tokens_per_s": sum(r["output"] for r in completed) / duration,
        "cohort_p90_ttft_s": percentile((r["ttft"] for r in launched), 0.90),
        "cohort_p90_e2e_s": percentile(
            (r["finish"] - r["time"] for r in launched), 0.90
        ),
        "cohort_p90_tpot_ms": percentile(
            (
                r["tpot"] * 1000
                for r in launched
                if r["tpot"] is not None and r["output"] > 1
            ),
            0.90,
        ),
    }


def fit_uncached_scale(replay, telemetry):
    lo, hi = telemetry["fit_window_s"]
    target = telemetry["fit_prompt_token_counts"]["local_compute"]
    inputs = [
        (r["input"], r["mapped_potential"] // 1408 * 1408)
        for r in replay["points"]["c264"]
        if lo <= r["time"] < hi
    ]
    if not inputs or target <= 0:
        raise ValueError(
            "a c264 training window and positive local-compute count are required"
        )

    def projected(scale):
        return sum(
            prompt
            - max(0, prompt - max(1, math.ceil((prompt - prefix) * scale)))
            // 1408
            * 1408
            for prompt, prefix in inputs
        )

    low, high = 0.00001, 8.0
    for _ in range(20):
        mid = (low + high) / 2
        if projected(mid) < target:
            low = mid
        else:
            high = mid
    scale = (low + high) / 2
    return {
        "fit_point": "c264",
        "fit_window_s": [lo, hi],
        "source": telemetry["source"],
        "measured_local_compute_tokens": target,
        "baseline_local_compute_tokens": sum(
            prompt - prefix for prompt, prefix in inputs
        ),
        "fitted_local_compute_tokens": projected(scale),
        "uncached_scale": scale,
        "prefix_basis": "source suffix length mapped onto the replay prompt when source length differs",
    }


def fit_prefill_time_scale(
    replay, calibration, batch_tokens, *, scheduler_options=None
):
    p, d = VllmTiming(PREFILL[0]), VllmTiming(DECODE[0], draft_tokens=4)
    d.acceptance = 3.46
    factor, bandwidth, _, _ = SCENARIOS["optimistic"]
    lo, hi = calibration["fit_window_s"]
    windows = []
    for start in (300, 900, 1500):
        if start - 60 < lo or start + 120 > hi:
            raise ValueError(
                "c264 training windows must fit inside the calibration range"
            )
        selected = [
            row
            for row in replay["points"]["c264"]
            if start - 60 <= row["time"] < start + 120
        ]
        reference = percentile(
            (row["hardware_ttft_s"] for row in selected if row["time"] >= start), 0.90
        )
        trace = [
            make_request(
                i,
                row["time"] - start + 60,
                row["input"],
                row["output"],
                row["mapped_potential"],
                1.0,
                prefix_unit=1408,
                uncached_scale=calibration["uncached_scale"],
            )
            for i, row in enumerate(selected)
        ]
        windows.append((start, reference, trace))

    scores = []
    scheduler_options = scheduler_options or {}
    for scale in (0.78, 0.84, 0.87, 0.90, 0.93, 0.96, 1.0):
        errors = []
        for _, measured, trace in windows:
            sim = simulate(
                trace,
                {"ttft": 10, "tpot": 0.05},
                1,
                2,
                p,
                d,
                factor,
                bandwidth,
                d_count=3,
                include_completions=True,
                prefill_batch_tokens=batch_tokens,
                prefill_batch_time_scale=scale,
                **scheduler_options,
            )
            estimate = percentile(
                (row["ttft"] for row in sim["completions"] if row["time"] >= 60), 0.90
            )
            errors.append(abs(math.log(estimate / measured)))
        scores.append(
            {"scale": scale, "mean_abs_log_p90_ttft_error": sum(errors) / len(errors)}
        )
    best = min(scores, key=lambda trial: trial["mean_abs_log_p90_ttft_error"])
    return {
        "prefill_time_scale": best["scale"],
        "timing_fit_subwindows_s": [[start, start + 120] for start, _, _ in windows],
        "timing_fit_scores": scores,
    }


def compare(
    replay, *, calibration=None, batch_tokens=PREFILL_BATCH_TOKENS, client_ttft=False
):
    p_timing, d_timing = VllmTiming(PREFILL[0]), VllmTiming(DECODE[0])
    old_draft_timing = VllmTiming(DECODE[0], draft_tokens=4)
    factor, bandwidth, prefix, _ = SCENARIOS["optimistic"]
    cases = [
        ("conservative", SCENARIOS["conservative"], d_timing, PREFIX_UNIT),
        ("central", SCENARIOS["central"], d_timing, PREFIX_UNIT),
        ("optimistic", SCENARIOS["optimistic"], d_timing, PREFIX_UNIT),
        (
            "optimistic_matched_draft",
            (factor, bandwidth, prefix, 3.46),
            old_draft_timing,
            1408,
        ),
    ]
    if calibration is not None:
        old_settings = (factor, bandwidth, prefix, 3.46)
        cases = [
            ("legacy", old_settings, old_draft_timing, 1408),
            ("batched", old_settings, old_draft_timing, 1408),
            ("batched_calibrated_cache", old_settings, old_draft_timing, 1408),
            ("batched_calibrated_prefill", old_settings, old_draft_timing, 1408),
        ]
        if client_ttft:
            cases = cases[-1:]
    warm, duration = replay["warmup_s"], replay["measurement_s"]
    output = []
    for label, requests in replay["points"].items():
        measure_start, measure_duration = warm, duration
        if calibration is not None and label == "c264":
            measure_start = max(warm, calibration["fit_window_s"][1])
            measure_duration = warm + duration - measure_start
            if measure_duration <= 0:
                raise ValueError(
                    "the replay must extend beyond the c264 calibration window"
                )
        rid, p_count, d_count, published_ttft, published_tput = POINTS[label]
        gpus = 8 * (p_count + d_count)
        hardware = [
            r
            | {
                "finish": r["hardware_end"],
                "ttft": r["hardware_ttft_s"],
                "tpot": r["hardware_tpot_s"],
            }
            for r in requests
        ]
        measured = metrics(hardware, measure_start, measure_duration, gpus)
        summary = {
            "point": label,
            "prefill_workers": p_count,
            "decode_workers": d_count,
            "hardware_result_id": rid,
            "hardware_timeline": f"{INFERENCE_X}/request-timeline?id={rid}",
            "hardware_launch": f"{INFERENCE_X}/reproduce?id={rid}",
            "published_p90_ttft_s": published_ttft,
            "published_total_tokens_per_s_per_gpu": published_tput,
            "hash_matched_requests": sum(r["matched_hash"] for r in requests),
            "replayed_requests_including_warmup": len(requests),
            "evaluation_start_s": measure_start,
            "evaluation_duration_s": measure_duration,
            "measured_on_same_arrivals": measured,
            "simulated": {},
        }
        for scenario, (
            factor,
            bandwidth,
            prefix,
            accepted,
        ), decoder, prefix_unit in cases:
            decoder.acceptance = accepted
            is_corrected = scenario.startswith("batched")
            is_calibrated = scenario.startswith("batched_calibrated")
            uncached_scale = calibration["uncached_scale"] if is_calibrated else 1.0
            prefix_key = "mapped_potential" if is_calibrated else "potential"
            time_scale = (
                calibration["prefill_time_scale"]
                if scenario == "batched_calibrated_prefill"
                else 1.0
            )
            trace = [
                make_request(
                    i,
                    row["time"],
                    row["input"],
                    row["output"],
                    row[prefix_key],
                    prefix,
                    prefix_unit=prefix_unit,
                    uncached_scale=uncached_scale,
                )
                for i, row in enumerate(requests)
            ]
            result = simulate(
                trace,
                {"ttft": 10, "tpot": 0.05},
                1,
                p_count,
                p_timing,
                decoder,
                factor,
                bandwidth,
                d_count=d_count,
                include_completions=True,
                prefill_batch_tokens=batch_tokens if is_corrected else None,
                prefill_batch_time_scale=time_scale,
                first_token_on_decode=client_ttft,
            )
            rows = [
                r | {"finish": r["first"] + (r["output"] - 1) * r["tpot"]}
                for r in result.pop("completions")
            ]
            if len(rows) != len(requests):
                raise ValueError(
                    "comparison requires accounting for all dispatched requests"
                )
            model = metrics(rows, measure_start, measure_duration, gpus)
            measure_end = measure_start + measure_duration
            model["uncached_tokens_per_s"] = (
                sum(
                    r["input"] - r["prefix_hit"]
                    for r in trace
                    if measure_start <= r["time"] < measure_end
                )
                / measure_duration
            )
            model["mean_requests_per_prefill_batch"] = result.get(
                "mean_requests_per_prefill_batch"
            )
            model["cohort_p90_admission_wait_s"] = percentile(
                (r["queue"] for r in rows if measure_start <= r["time"] < measure_end),
                0.90,
            )
            if client_ttft:
                model["cohort_p90_after_transfer_first_token_s"] = percentile(
                    (
                        r["first"] - r["transfer_end"]
                        for r in rows
                        if measure_start <= r["time"] < measure_end
                    ),
                    0.90,
                )
            model["decode_state_blocked"] = result["blocked_admission_attempts"][
                "decode_state"
            ]
            model["decode_kv_blocked"] = result["blocked_admission_attempts"][
                "decode_kv"
            ]
            model["ttft_ratio_to_hardware"] = (
                model["cohort_p90_ttft_s"] / measured["cohort_p90_ttft_s"]
            )
            model["throughput_pct_error"] = 100 * (
                model["total_tokens_per_s_per_gpu"]
                / measured["total_tokens_per_s_per_gpu"]
                - 1
            )
            summary["simulated"][scenario] = model
            print(label, scenario, model, flush=True)
        output.append(summary)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, help="optional complete AgentX traces.jsonl"
    )
    parser.add_argument("--offset", type=float, default=600)
    parser.add_argument("--warmup", type=float, default=60)
    parser.add_argument("--window", type=float, default=120)
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="rebuild replay inputs from saved timelines",
    )
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--corrected",
        action="store_true",
        help="validate batching and the c264 cache calibration",
    )
    parser.add_argument("--batch-tokens", type=int, default=PREFILL_BATCH_TOKENS)
    args = parser.parse_args()
    args.replay = args.replay or RAW_CACHE / (
        "replay-source-mapped.json.gz" if args.corrected else "replay.json.gz"
    )
    args.output = args.output or ROOT / "results" / (
        "k31-inferencex-corrected.json"
        if args.corrected
        else "k31-inferencex-reproduction.json"
    )
    if args.prepare:
        replay = prepare(args.warmup, args.window, args.offset, args.source)
        args.replay.parent.mkdir(parents=True, exist_ok=True)
        args.replay.write_bytes(gzip.compress(json.dumps(replay).encode()))
    else:
        replay = read_json(args.replay)
    calibration = None
    if args.corrected:
        telemetry = read_json(RAW_CACHE / "prefill-telemetry.json")
        calibration = fit_uncached_scale(replay, telemetry["c264"])
        calibration.update(
            fit_prefill_time_scale(replay, calibration, args.batch_tokens)
        )
    results = compare(replay, calibration=calibration, batch_tokens=args.batch_tokens)
    args.output.write_text(
        json.dumps(
            {
                "dashboard_run_id": 44024134778,
                "newer_run_id": 45721901406,
                "newer_dashboard_points_aggregate_only": NEWER,
                "trace_source": replay["trace_source"],
                "method": "Replay actual request dispatch times; metrics use fixed window, TTFT/TPOT use arrival cohort.",
                "hardware_variant": "November 17 InferenceX recipe, 4 draft tokens and 1408-token prefix units",
                "simulator_variant": "Current November 25 Cookbook model, 5 draft tokens and 704-token prefix units",
                "matched_draft_variant": "Optimistic timing with 4 draft tokens, 3.46 accepted tokens and 1408-token prefix units",
                "prefix_fallback": "Prior turn inputs and outputs if no matching public prefix hash",
                "corrected_prefix_fallback": "Prefer reuse supported by source-trace suffix geometry when a replayed prompt's token count differs, followed by c264-only local-compute calibration",
                "profiling_offset_s": replay["profile_offset_s"],
                "warmup_s": replay["warmup_s"],
                "measurement_s": replay["measurement_s"],
                "cache_calibration": calibration,
                "prefill_batch_tokens": args.batch_tokens if args.corrected else None,
                "prefill_telemetry": telemetry if args.corrected else None,
                "results": results,
            },
            indent=2,
        )
        + "\n"
    )
    with args.output.with_suffix(".csv").open("w", newline="") as stream:
        keys = list(results[0]["measured_on_same_arrivals"])
        writer = csv.writer(stream)
        writer.writerow(
            [
                "point",
                "prefill",
                "decode",
                "source",
                *keys,
                "ttft_ratio_to_hardware",
                "throughput_pct_error",
                "uncached_tokens_per_s",
                "mean_requests_per_prefill_batch",
            ]
        )
        for point in results:
            for label, data in [
                ("hardware", point["measured_on_same_arrivals"]),
                *point["simulated"].items(),
            ]:
                writer.writerow(
                    [
                        point["point"],
                        point["prefill_workers"],
                        point["decode_workers"],
                        label,
                        *(data.get(k) for k in keys),
                        data.get("ttft_ratio_to_hardware"),
                        data.get("throughput_pct_error"),
                        data.get("uncached_tokens_per_s"),
                        data.get("mean_requests_per_prefill_batch"),
                    ]
                )


if __name__ == "__main__":
    main()
