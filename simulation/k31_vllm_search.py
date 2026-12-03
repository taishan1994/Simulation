"""CPU-only vLLM Kimi K3.1 Pro P/D search using public AgentX traces."""

import argparse
import csv
import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass
from functools import cache, lru_cache
from pathlib import Path

from k31_pd_search import MODEL_CONFIG, ROOT, SOURCE, UPSTREAM, simulate

TRACE_REVISION = "23f152f6f0f9399a85901b89a6458def0ef16729"
TRACE_URL = f"https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126/tree/{TRACE_REVISION}"
PRESET_URL = (
    "https://recipes.vllm.ai/moonshotai/Kimi-K3.1-Pro/presets/b300_agentx_pd.json"
)
PRESET_SNAPSHOT = UPSTREAM / "vllm-b300-pd-preset.json"
SCENARIOS = {
    "conservative": (2.2, 12.5, 0.80, 2.5),
    "central": (1.5, 35.0, 0.94, 3.2),
    "optimistic": (1.2, 75.0, 1.0, 3.8),
}
NODE_GPUS = 8
PREFIX_UNIT = 704
DRAFT = 5
PREFILL_CHUNK = 4096
PREFILL_BATCH_TOKENS = 16_384


@dataclass(frozen=True)
class Shape:
    name: str
    role: str
    tp: int
    ep: int
    dcp: int = 8
    running: int = 128
    utilization: float = 0.98

    @property
    def nodes(self):
        return self.tp // NODE_GPUS


PREFILL = (
    Shape("cookbook_ep8", "prefill", 8, 8, running=32, utilization=0.97),
    Shape("tp8_no_ep", "prefill", 8, 1, running=32, utilization=0.97),
)
DECODE = (
    Shape("cookbook_no_ep", "decode", 8, 1),
    Shape("tp8_ep8", "decode", 8, 8),
    Shape("tp16_two_nodes", "decode", 16, 1),
)


class VllmTiming:
    def __init__(self, shape, *, draft_tokens=DRAFT):
        # k31_pd_search registers the patched AISim source tree on import.
        from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel
        from aisim_core.sdk.config_builders import build_model_config
        from aisim_core.sdk.models import get_model

        self.shape = shape
        self.ranks = shape.tp
        self.draft_tokens = draft_tokens
        self.prefill_chunk_tokens = PREFILL_CHUNK
        self.acceptance = 3.2
        model_dir = str(MODEL_CONFIG)
        moe_tp = shape.tp // shape.ep
        opts = {
            "tp": shape.tp,
            "dcp": shape.dcp,
            "moe_tp_size": moe_tp,
            "moe_ep_size": shape.ep,
            "moe_quant_mode": "w4a8_mxfp4_mxfp8",
        }
        self.estimator = RustForwardPassPerfModel.best_available(
            ForwardPassPerfModelConfig(
                model=model_dir,
                system="b300_sxm",
                backend="vllm",
                backend_version="0.35.0",
                worker_type=shape.role,
                estimation_mode="op_level",
                database_mode="SOL",
                systems_paths=(str(SOURCE / "aisim_core/systems"),),
                **opts,
            )
        )
        model = get_model(
            model_dir,
            build_model_config(
                shape.tp,
                1,
                1,
                moe_tp,
                shape.ep,
                dcp_size=shape.dcp,
                moe_quant_mode=opts["moe_quant_mode"],
            ),
            "vllm",
        )
        self.state_bytes = int(model.get_kvcache_rank_bytes_per_sequence(0))
        self.token_bytes = model.get_kvcache_elements_per_token()
        self.weights_bytes = int(model.get_resident_weights_bytes())
        self.state_slots = shape.running
        # Budget proxy for the hybrid allocator. The draft/graph/workspace
        # reserve is independent of the target state and token allocations.
        reserve = 10 * 2**30
        usable = int(288_400_343_040 * shape.utilization) - self.weights_bytes - reserve
        self.kv_pages = (usable - self.state_slots * self.state_bytes) // (
            64 * self.token_bytes
        )
        if self.kv_pages < 1:
            raise ValueError(f"no remaining KV capacity for {shape.name}")

    def pages(self, tokens):
        return math.ceil(tokens / (64 * self.shape.dcp))

    @cache  # noqa: B019 - timing models live for the entire search
    def prefill_seconds(self, tokens, cached=0):
        return (
            1.10
            * sum(
                self.estimator.predict_prefill_latency(
                    1, min(tokens, prefix + PREFILL_CHUNK), prefix
                )
                for prefix in range(cached, tokens, PREFILL_CHUNK)
            )
            / 1000
        )

    def prefill_batch_seconds(self, chunks):
        total = sum(tokens for _, tokens in chunks)
        # The native Kimi graph takes aggregate lengths. Weight past KV by
        # query tokens so small tails do not dominate a long chunk's cost.
        past = sum(prefix * tokens for prefix, tokens in chunks) * len(chunks) // total
        return self._prefill_batch_seconds(len(chunks), total, past)

    @lru_cache(maxsize=65_536)  # noqa: B019 - shared across a bounded sweep
    def _prefill_batch_seconds(self, requests, tokens, past):
        latency = self.estimator.estimate_forward_pass_time_ms(
            [
                {
                    "version": 1,
                    "scheduled_requests": {
                        "num_prefill_requests": requests,
                        "sum_prefill_tokens": tokens,
                        "sum_prefill_kv_tokens": past,
                    },
                }
            ]
        )
        if latency is None:
            raise RuntimeError("native estimator did not return a prefill step latency")
        return 1.10 * latency / 1000

    @cache  # noqa: B019 - reuse raw timing across scenarios and load points
    def verification_seconds(self, batch, context):
        def target(rows):
            return (
                self.estimator.static_phase_latency(
                    batch_size=rows,
                    input_tokens=context,
                    output_tokens=2,
                    prefill=False,
                )
                / 1000
            )

        # One wide target verification and a separate draft cost allowance.
        return target(batch * (self.draft_tokens + 1)) + 0.20 * target(batch)

    def decode_seconds(self, batch, context):
        return self.verification_seconds(batch, context) / self.acceptance

    def metadata(self):
        return asdict(self.shape) | {
            "nodes": self.shape.nodes,
            "pp": 1,
            "attention_dp_per_worker": 1,
            "moe_tp": self.ranks // self.shape.ep,
            "target_weight_bytes_per_rank": self.weights_bytes,
            "target_kda_bytes_per_rank": self.state_bytes,
            "latent_plus_index_bytes_per_token": self.token_bytes,
            "state_slots": self.state_slots,
            "kv_pages_per_rank": self.kv_pages,
        }


def extract_sessions(directory):
    """Derive prefix overlap from exact block paths within each sampled session."""
    parsed = {}
    for path in sorted(directory.glob("*.jsonl")):
        with path.open("rb") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except (ValueError, UnicodeError):
                    continue  # partial lines at range boundaries
                if (
                    not isinstance(row, dict)
                    or not row.get("requests")
                    or row["id"] in parsed
                ):
                    continue
                block_size = row["block_size"]
                requests = []
                for req in row["requests"]:
                    if req.get("type") == "subagent":
                        requests.extend(
                            (req["t"] + child["t"], child)
                            for child in req.get("requests", [])
                        )
                    else:
                        requests.append((req["t"], req))
                root = {}
                samples = []
                for _, req in sorted(requests, key=lambda item: item[0]):
                    if not req.get("in") or not req.get("out"):
                        continue
                    ids = req.get("hash_ids", [])
                    branch = root
                    matched = 0
                    for key in ids:
                        if key not in branch:
                            break
                        matched += 1
                        branch = branch[key]
                    for key in ids[matched:]:
                        branch = branch.setdefault(key, {})
                    samples.append(
                        [
                            req["in"],
                            req["out"],
                            min(matched * block_size, req["in"] - 1),
                        ]
                    )
                if samples:
                    parsed[row["id"]] = samples
    if len(parsed) < 12:
        raise ValueError(
            "need at least 12 public AgentX sessions across the trace ranges"
        )
    # Stable disjoint session membership across the two scans and the holdout.
    return [
        parsed[key]
        for key in sorted(
            parsed, key=lambda text: hashlib.sha256(text.encode()).digest()
        )
    ]


def sampled_trace(sessions, split, seed, count, prefix_fraction):
    rng = random.Random(seed)
    pool = [r for i, session in enumerate(sessions) if i % 3 == split for r in session]
    trace = []
    time = 0.0
    for i in range(count):
        time += rng.expovariate(1)
        input_len, output_len, potential = rng.choice(pool)
        trace.append(
            make_request(i, time, input_len, output_len, potential, prefix_fraction)
        )
    return trace


def make_request(
    index,
    time,
    input_len,
    output_len,
    potential,
    prefix_fraction,
    *,
    prefix_unit=PREFIX_UNIT,
    uncached_scale=1.0,
):
    prefix = int(potential * prefix_fraction) // prefix_unit * prefix_unit
    if uncached_scale != 1.0:
        cold = max(1, math.ceil((input_len - prefix) * uncached_scale))
        prefix = max(0, input_len - cold) // prefix_unit * prefix_unit
    # Charge a host read on each role. Let only half the prefix bypass
    # NIXL as a proxy for overlap between the two workers' store hits.
    host_bytes = prefix * 15_456
    return {
        "i": index,
        "time": time,
        "input": input_len,
        "output": output_len,
        "prefix_hit": prefix,
        "prefill_host_s": host_bytes / 45e9,
        "decode_host_s": host_bytes / 90e9,
        "decode_host_tokens": prefix // 2,
    }


def sweep(sessions, count, thresholds, *, prefill_batch_tokens=None):
    p_timings = [VllmTiming(shape) for shape in PREFILL]
    d_timings = [VllmTiming(shape) for shape in DECODE]
    rows, references = [], []
    rates = (
        0.1,
        0.25,
        0.5,
        0.8,
        1.15,
        1.65,
        2.4,
        3.0,
        3.5,
        3.8,
        4.1,
        4.4,
        4.7,
        5.0,
        5.3,
        5.6,
        6.25,
        7.5,
        11,
        16,
        20,
        24,
        28,
        34,
        40,
    )
    for scenario, (factor, bandwidth, prefix, accepted) in SCENARIOS.items():
        traces = [
            sampled_trace(sessions, split, 20261128 + split, count, prefix)
            for split in range(3)
        ]
        for d in d_timings:
            d.acceptance = accepted
        candidates = []
        for p in p_timings:
            for d in d_timings:
                for pn in range(1, 8):
                    dn, remainder = divmod(8 - pn, d.shape.nodes)
                    if remainder:
                        continue
                    settings = (
                        thresholds,
                        pn,
                        p,
                        d,
                        factor,
                        bandwidth,
                        dn,
                        prefill_batch_tokens,
                    )
                    points, best = evaluate_rates(traces[:2], settings, rates)
                    row = {
                        "scenario": scenario,
                        "prefill": p.shape.name,
                        "decode": d.shape.name,
                        "p_workers": pn,
                        "d_workers": dn,
                        "p_nodes": pn,
                        "d_nodes": dn * d.shape.nodes,
                        "experimental": d.shape.nodes > 1,
                        "best": best,
                        "points": points,
                    }
                    rows.append(row)
                    if best:
                        candidates.append(row)
                        row["held_out"] = check_holdout(
                            traces[2], settings, points, best
                        )
                    row["holdout_low_load"] = simulate(
                        traces[2],
                        thresholds,
                        rates[0],
                        pn,
                        p,
                        d,
                        factor,
                        bandwidth,
                        d_count=dn,
                        prefill_batch_tokens=prefill_batch_tokens,
                    )
        settings = (
            thresholds,
            2,
            p_timings[0],
            d_timings[0],
            factor,
            bandwidth,
            3,
            prefill_batch_tokens,
        )
        points, best = evaluate_rates(traces[:2], settings, rates)
        references.append(
            {
                "scenario": scenario,
                "best": best,
                "points": points,
                "held_out": check_holdout(traces[2], settings, points, best)
                if best
                else [],
            }
        )
        confirmed = sum(
            any(p["feasible"] for p in row["held_out"]) for row in candidates
        )
        print(
            f"{scenario}: {len(candidates)} feasible 64-GPU shapes, {confirmed} passed holdout",
            flush=True,
        )
    return rows, references, [t.metadata() for t in p_timings + d_timings]


def check_holdout(trace, settings, points, best):
    thresholds, pn, p, d, factor, bandwidth, dn, batch_tokens = settings
    eligible = sorted(
        (
            point
            for point in points
            if point["feasible"] and point["rate"] <= best["rate"]
        ),
        key=lambda point: -point["goodput"],
    )
    results = []
    for point in eligible:
        result = simulate(
            trace,
            thresholds,
            point["rate"],
            pn,
            p,
            d,
            factor,
            bandwidth,
            d_count=dn,
            prefill_batch_tokens=batch_tokens,
        )
        result["min_split_goodput"] = min(point["goodput"], result["goodput"])
        results.append(result)
        if result["feasible"]:
            break
    return results


def evaluate_rates(traces, settings, rates):
    thresholds, pn, p, d, factor, bandwidth, dn, batch_tokens = settings

    def score(rate):
        runs = [
            simulate(
                t,
                thresholds,
                rate,
                pn,
                p,
                d,
                factor,
                bandwidth,
                d_count=dn,
                prefill_batch_tokens=batch_tokens,
            )
            for t in traces
        ]
        return {
            "rate": rate,
            "goodput": min(r["goodput"] for r in runs),
            "feasible": all(r["feasible"] for r in runs),
            "runs": runs,
        }

    points = [score(rate) for rate in rates]
    best = max(
        (p for p in points if p["feasible"]), key=lambda p: p["goodput"], default=None
    )
    if best:
        higher = next((p for p in points if p["rate"] > best["rate"]), None)
        if higher and not higher["feasible"]:
            low, high = best["rate"], higher["rate"]
            for _ in range(2):
                mid = score((low + high) / 2)
                points.append(mid)
                if mid["feasible"]:
                    low = mid["rate"]
                    best = max((best, mid), key=lambda p: p["goodput"])
                else:
                    high = mid["rate"]
    return sorted(points, key=lambda p: p["rate"]), best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=int, default=220)
    parser.add_argument("--ttft", type=float, default=10.0)
    parser.add_argument("--tpot-ms", type=float, default=50.0)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--prefill-batch-tokens",
        type=int,
        help="enable chunked Prefill scheduling with this token budget",
    )
    args = parser.parse_args()
    if args.requests < 20 or min(args.ttft, args.tpot_ms) <= 0:
        parser.error("use at least 20 requests and positive latency limits")
    if args.prefill_batch_tokens is not None and args.prefill_batch_tokens < 1:
        parser.error("prefill batch token budget must be positive")
    args.output = args.output or ROOT / "results" / (
        "k31-vllm-pd-batched-search.json"
        if args.prefill_batch_tokens
        else "k31-vllm-pd-search.json"
    )
    trace_root = UPSTREAM / "agentx-ranges"
    sessions = extract_sessions(trace_root)
    preset = json.loads(PRESET_SNAPSHOT.read_text())
    thresholds = {"ttft": args.ttft, "tpot": args.tpot_ms / 1000}
    rows, baseline, shapes = sweep(
        sessions,
        args.requests,
        thresholds,
        prefill_batch_tokens=args.prefill_batch_tokens,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "model": "moonshotai/Kimi-K3.1-Pro",
                "backend": "vllm",
                "timing": "native AISim SOL",
                "prefill_batch_tokens": args.prefill_batch_tokens,
                "nodes": 8,
                "gpus_per_node": 8,
                "scenarios": SCENARIOS,
                "thresholds": thresholds,
                "cookbook": PRESET_URL,
                "cookbook_source": preset["source"],
                "cookbook_images": preset["image"],
                "cookbook_points": {
                    key: point["label"] for key, point in preset["points"].items()
                },
                "trace_url": TRACE_URL,
                "sessions": len(sessions),
                "source_requests": sum(map(len, sessions)),
                "replay_requests_per_split": args.requests,
                "draft_length": DRAFT,
                "published_p90_ttft_s": {"c264": 3.99, "c640": 7.74},
                "c264_topology_offline_reference": baseline,
                "shapes": shapes,
                "rows": rows,
            },
            indent=2,
        )
        + "\n"
    )
    keys = [
        "scenario",
        "prefill",
        "decode",
        "p_workers",
        "d_workers",
        "p_nodes",
        "d_nodes",
        "experimental",
    ]
    with args.output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                *keys,
                "scan_offered_rps",
                "scan_goodput",
                "confirmed_offered_rps",
                "confirmed_goodput",
                "holdout_p95_ttft_s",
                "holdout_p95_tpot_s",
            ]
        )
        ranked = []
        for row in rows:
            best = row["best"] or {}
            confirmed = next(
                (point for point in row.get("held_out", []) if point["feasible"]), {}
            )
            ranked.append((row, best, confirmed))
        ranked.sort(
            key=lambda r: (
                r[0]["scenario"],
                -r[2].get("min_split_goodput", 0),
                -r[1].get("goodput", 0),
            )
        )
        for row, best, confirmed in ranked:
            writer.writerow(
                [
                    *(row[k] for k in keys),
                    best.get("rate"),
                    best.get("goodput"),
                    confirmed.get("offered_rps"),
                    confirmed.get("min_split_goodput"),
                    confirmed.get("p95_ttft_s"),
                    confirmed.get("p95_tpot_s"),
                ]
            )


if __name__ == "__main__":
    main()
