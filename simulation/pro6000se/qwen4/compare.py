"""Qwen4 FP8 operator roofline and archived single-GPU service measurements."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.ticker import NullLocator


OUT = Path(__file__).resolve().parent
REPORTS = OUT / "inputs"
BW = 1.597e12
BF16 = 467.800534963698e12
FP8 = 2 * BF16
HIDDEN, INTER, TOPK, EXPERTS, VOCAB = 2048, 512, 8, 256, 248320
Q_HEADS, KV_HEADS, HEAD = 16, 2, 256
GDN_LAYERS, QSA_LAYERS = 30, 10
GDN_STATE = 32 * 128 * 128
GDN_QKV, GDN_V = (2 * 16 + 32) * 128, 32 * 128
INDEX_DIM, INDEX_HEADS, COMPRESS, BUDGET = 128, 4, 4, 2048
KV_BYTES_PER_ROW = 576  # NVFP4 K and V values plus FP8 scales per 16 elements
PREFILL_BUDGET = 16384


def load(name):
    return json.loads((REPORTS / name).read_text(encoding="utf-8-sig"))


def roofline(ops, traffic, peak=BF16):
    return max(ops / peak, traffic / BW)


def gemm(m, k, n):
    return roofline(2 * m * k * n, 2 * (k * n + m * (k + n)))


def moe(rows, routed_decode=False):
    visits = rows * TOPK
    distinct = min(EXPERTS, visits)
    if routed_decode:
        # R21 traced 129 active experts per layer at 292 verified rows.
        # Reuse the trace as an effective routing pool and extrapolate with
        # expected distinct experts under independent top-k sets.
        pool = 129
        distinct = pool * (1 - (1 - TOPK / pool) ** rows)
    weight = 3 * HIDDEN * INTER * distinct
    activations = visits * (2 * HIDDEN + 3 * INTER)
    routed = roofline(6 * visits * HIDDEN * INTER, weight + activations, FP8)
    shared = gemm(rows, HIDDEN, 2 * INTER) + gemm(rows, INTER, HIDDEN)
    return routed + shared + gemm(rows, HIDDEN, EXPERTS)


def sparse_attention(rows, unique_kv_rows, index_keys, selected_pairs, index_pairs):
    # Projection dimensions include the Q output gate and compressed K indexer.
    qkv_dim = (2 * Q_HEADS + 2 * KV_HEADS) * HEAD
    projections = (gemm(rows, HIDDEN, qkv_dim)
                   + gemm(rows, Q_HEADS * HEAD, HIDDEN)
                   + gemm(rows, HIDDEN, (INDEX_HEADS + 1) * INDEX_DIM))
    # BF16 arithmetic for QK/PV, with one ideal read of distinct packed K/V.
    attn = roofline(4 * selected_pairs * Q_HEADS * HEAD,
                    unique_kv_rows * KV_BYTES_PER_ROW + 4 * rows * Q_HEADS * HEAD)
    indexer = roofline(2 * index_pairs * INDEX_HEADS * INDEX_DIM,
                       (rows * INDEX_HEADS + index_keys) * INDEX_DIM, FP8)
    return projections + attn + indexer


def target(rows, sequences, unique_kv_rows, index_keys, selected_pairs, index_pairs, logits, decode):
    projections = (gemm(rows, HIDDEN, GDN_QKV + GDN_V + 64)
                   + gemm(rows, GDN_V, HIDDEN))
    # Dominant state contractions. Read and commit one BF16 state per request
    # on each decode step, with the intermediate speculative states fused away.
    gdn = roofline(6 * rows * GDN_STATE,
                   2 * rows * (GDN_QKV + GDN_V) + 4 * sequences * GDN_STATE * decode)
    return (GDN_LAYERS * (projections + gdn)
            + QSA_LAYERS * sparse_attention(rows, unique_kv_rows, index_keys, selected_pairs, index_pairs)
            + (GDN_LAYERS + QSA_LAYERS) * moe(rows, routed_decode=decode)
            + gemm(logits, HIDDEN, VOCAB))


def prefill_bound(length, batch):
    total = 0.0
    per_request_chunk = PREFILL_BUDGET // batch
    for start in range(0, length, per_request_chunk):
        stop = min(length, start + per_request_chunk)
        rows = batch * (stop - start)
        selected = sum(min(i, BUDGET) for i in range(start + 1, stop + 1)) * batch
        index = sum((i + COMPRESS - 1) // COMPRESS for i in range(start + 1, stop + 1)) * batch
        logits = batch if stop == length else 0
        index_keys = batch * ((stop + COMPRESS - 1) // COMPRESS)
        total += target(rows, batch, batch * stop, index_keys, selected, index, logits, False)
    return length * batch / total


def decode_bound(batch, context, emitted):
    width = 4
    selected = batch * min(context, BUDGET)
    index = batch * ((context + COMPRESS - 1) // COMPRESS)
    unique = selected  # ideal union for nearby query rows of the same request
    rows = batch * width
    verify = target(rows, batch, unique, index, selected * width, index * width, rows, True)
    draft = 3 * (sparse_attention(batch, unique, index, selected, index)
                 + moe(batch, routed_decode=True) + gemm(batch, HIDDEN, VOCAB))
    return emitted / (verify + draft)


def case_results():
    lil = load("r0-lil-comparison.json")
    fixed = load("prefix-cache-off-baseline.json")
    r0_scan = {entry["output_tokens"]: entry for entry in load("mean-sla-mtp3-baseline.json")}
    r0_prefill = next(point for point in r0_scan[1]["tested"] if point["concurrency"] == 8)
    r0_decode = r0_scan[1024]["selected"]
    assert r0_prefill["cache_hits_delta"] == r0_decode["cache_hits_delta"] == 0
    candidate = load("target-fp8-service.json")["candidate"]
    acceptance = load("target-fp8-r41-decode-phases.json")["candidate"]["acceptance"]
    emitted = 73 * (1 + 3 * acceptance["accepted"] / acceptance["drafted"])
    rows = [
        dict(phase="Prefill", case="固定 8K · C8", original=r0_prefill["input_tok_s"],
             baseline=fixed["prefill"]["input_tok_s"], r41=candidate["prefill"]["input_tok_s"],
             theory=prefill_bound(8192, 2), prompt=8192, batch_model=2, emitted_per_step=None,
             r0_concurrency=8, r0_prefix_cache="enabled_zero_hits"),
        dict(phase="Decode", case="固定 8K · C47 → C73", original=r0_decode["output_tok_s"],
             baseline=fixed["decode"]["output_tok_s"], r41=candidate["decode"]["output_tok_s"],
             theory=decode_bound(73, 8192 + 512, emitted), prompt=8192 + 512, batch_model=73,
             emitted_per_step=emitted, r0_concurrency=r0_decode["concurrency"],
             r0_prefix_cache="enabled_zero_hits"),
    ]
    for raw in lil["prefill"]:
        new = raw["candidate"]
        length = new["prompt_tokens"]
        rows.append(dict(phase="Prefill", case=f"LIL {raw['context'] // 1024}K · C1",
                         original=raw["original"]["input_tok_s"], baseline=raw["baseline"]["input_tok_s"],
                         r41=new["input_tok_s"], theory=prefill_bound(length, 1), prompt=length,
                         batch_model=1, emitted_per_step=None,
                         r0_concurrency=1, r0_prefix_cache="disabled"))
    for raw in lil["decode"]:
        old, base, new = (raw[k] for k in ("original", "baseline", "candidate"))
        if not all(r["valid_for_requested_concurrency"] for r in (old, base, new)):
            continue
        batch = raw["requested_concurrency"]
        context = round(new["input_seq_len_avg"] + new["output_seq_len_avg"] / 2)
        # LIL reports output tokens per active sequence per engine step.
        # Scale that observed ratio to the nominal batch modeled above.
        emitted = batch * new["effective_output_tokens_per_step"]
        rows.append(dict(phase="Decode", case=f"LIL {raw['context'] // 1024}K · C{batch}",
                         original=old["output_tok_s"], baseline=base["output_tok_s"],
                         r41=new["output_tok_s"], theory=decode_bound(batch, context, emitted),
                         prompt=context, batch_model=batch, emitted_per_step=emitted,
                         r0_concurrency=batch, r0_prefix_cache="disabled"))
    for row in rows:
        row["r41_vs_baseline_pct"] = 100 * (row["r41"] / row["baseline"] - 1)
        row["r41_vs_r0_pct"] = None if row["original"] is None else 100 * (row["r41"] / row["original"] - 1)
        row["r41_of_theory_pct"] = 100 * row["r41"] / row["theory"]
    return sorted(rows, key=lambda row: row["phase"] != "Prefill")


def draw(rows):
    font = Path("C:/Windows/Fonts/msyh.ttc")
    if font.exists():
        fontManager.addfont(str(font))
        plt.rcParams["font.family"] = FontProperties(fname=font).get_name()
    else:
        plt.rcParams["font.family"] = ["Noto Sans CJK SC", "DejaVu Sans"]
    fig, axes = plt.subplots(2, 1, figsize=(12.8, 8.9), height_ratios=[3, 6])
    fig.patch.set_facecolor("#f5f7fb")
    fig.subplots_adjust(left=.22, right=.79, top=.81, bottom=.13, hspace=.44)
    fig.text(.05, .948, "Qwen4-35B-A3B FP8 · 理论与实测",
             fontsize=23, weight="bold", color="#14253e")
    fig.text(.05, .91, "单卡 RTX PRO 6000 Blackwell SE   /   TP1   /   正式窗口无前缀缓存命中",
             fontsize=11, color="#495975")
    styles = [
        ("theory", "AISim SOL 估算", "#626e80", "D", -.22),
        ("original", "R0 实测", "#bd7850", "^", 0),
        ("r41", "R41 优化实测", "#07866d", "s", .22),
    ]
    for ax, phase in zip(axes, ("Prefill", "Decode")):
        cases = [row for row in rows if row["phase"] == phase]
        ax.set_xscale("log")
        all_x = [r[key] for r in cases for key, *_ in styles if r[key] is not None]
        ax.set_xlim(min(all_x) / 1.27, max(all_x) * 1.3)
        ax.set_yticks(range(len(cases)), [r["case"] for r in cases])
        ax.set_ylim(len(cases) - .45, -.55)
        ax.set_title(phase, loc="left", fontsize=13, pad=11, color="#14253e")
        direction = "处理输入" if phase == "Prefill" else "生成输出"
        ax.set_xlabel(f"每秒{direction}的 token 数 · 单卡（越右越快，对数刻度）",
                      color="#495975", labelpad=8)
        ax.tick_params(axis="both", which="both", length=0, pad=8, labelcolor="#334663")
        ticks = [100, 200, 500, 1000, 2000, 5000, 10000, 30000, 50000, 75000, 100000, 125000]
        ticks = [v for v in ticks if ax.get_xlim()[0] < v < ax.get_xlim()[1]]
        ax.set_xticks(ticks, [f"{v:,}" for v in ticks])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.grid(axis="x", color="#e5eaf1")
        ax.set_axisbelow(True)
        for i in range(len(cases) - 1):
            ax.axhline(i + .5, color="#d5deea", linewidth=.8)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for key, title, color, marker, offset in styles:
            points = [(r[key], i + offset) for i, r in enumerate(cases) if r[key] is not None]
            ax.scatter(*zip(*points), label=title, color=color, marker=marker, s=43, zorder=3)
        ax.text(1.085, 1.06, "R41 vs R0", transform=ax.transAxes,
                ha="center", fontsize=10, color="#495975")
        ax.text(1.245, 1.06, "R41 / 理论", transform=ax.transAxes,
                ha="center", fontsize=10, color="#495975")
        for i, row in enumerate(cases):
            delta = row["r41_vs_r0_pct"]
            ax.text(1.085, i, "—" if delta is None else f"{delta:+.2f}%",
                    transform=ax.get_yaxis_transform(), ha="center", va="center", fontsize=10,
                    color="#495975" if delta is None else "#075c50" if delta >= 0 else "#984d35")
            ax.text(1.245, i, f"{row['r41_of_theory_pct']:.1f}%",
                    transform=ax.get_yaxis_transform(), ha="center", va="center", fontsize=10,
                    color="#334663")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.045, .88),
               ncol=3, frameon=False, fontsize=10)
    fig.text(.05, .047, "固定 8K：R0 开缓存但命中为零，R41 关缓存。Decode 的 C47 → C73 是各自达标点，理论按 C73 计算。",
             fontsize=10, color="#495975")
    fig.text(.05, .024, "Decode 理论点使用 R41 每步有效输出和 R21 专家路由标定。LIL 仅保留各侧负载检查通过的场景。",
             fontsize=10, color="#495975")
    fig.savefig(OUT / "qwen4-sol-vs-r41.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    result = case_results()
    with (OUT / "qwen4-sol-vs-r41.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    draw(result)
