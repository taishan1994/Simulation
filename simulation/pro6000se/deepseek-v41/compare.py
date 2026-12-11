"""Combine native AISim SOL and archived local DeepSeek-V4.1 TP4 evidence."""

import csv
from pathlib import Path
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.ticker import NullLocator

from native_sol import Sol


OUT = Path(__file__).resolve().parent
DATA = OUT / "inputs"
OUTPUT_STEM = "dsv41-tp4-baseline-vs-fusion"


def load(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def compare(sol):
    fixed = {(r["stack"], r["scope"], int(r["output_tokens"])): r
             for r in load("serving-results.csv")}
    lil = {(r["stack"], r["scenario"], int(r["context_tokens"]),
            int(r["requested_concurrency"])): r for r in load("local-inference-lab-results.csv")}
    rows = []

    def add(phase, label, baseline, fusion, context, batch):
        if phase == "Prefill":
            native, adjusted = sol.prefill_ms(context), sol.prefill_ms(context, dma=True)
            tokens = context
            method = "native SOL + large TP AllReduce INT8 payload adjustment"
        else:
            native = adjusted = sol.decode_ms(batch, context)
            tokens = batch
            method = "native AR SOL, one token per request per step; no DSpark"
        b, o = map(float, (baseline["throughput_tok_s"], fusion["throughput_tok_s"]))
        theory = tokens * 1000 / adjusted
        rows.append(dict(phase=phase, case=label, baseline=b, optimized=o, theory=theory,
                         native_sol_tok_s=tokens * 1000 / native, theory_ms=adjusted,
                         model_context=context, model_batch=batch, theory_method=method,
                         optimized_vs_baseline_pct=100 * (o / b - 1),
                         optimized_of_theory_pct=100 * o / theory,
                         baseline_source=baseline.get("evidence", baseline.get("source")),
                         optimized_source=fusion.get("evidence", fusion.get("source"))))

    add("Prefill", "固定 8K · C4 → C6",
        fixed["baseline", "frontier_refresh", 1],
        fixed["fusion_selected", "independent_deployment_seed1002", 1], 8192, 1)
    for length in (32768, 131072):
        b = lil["baseline", "standalone_cold_prefill", length, 1]
        o = lil["fusion_selected", "standalone_cold_prefill", length, 1]
        add("Prefill", f"LIL {length // 1024}K · C1", b, o, int(o["prompt_tokens"]), 1)
    add("Decode", "固定 8K · C22 → C29",
        fixed["baseline", "frontier_refresh", 1024],
        fixed["fusion_selected", "independent_deployment_seed1002", 1024], 8192 + 512, 29)
    for length, concurrency in ((0, 1), (0, 8), (65536, 1), (131072, 1)):
        b = lil["baseline", "sustained_decode", length, concurrency]
        o = lil["fusion_selected", "sustained_decode", length, concurrency]
        assert b["valid_for_requested_concurrency"] == o["valid_for_requested_concurrency"] == "True"
        add("Decode", f"LIL {length // 1024}K · C{concurrency}", b, o,
            length + 1024, concurrency)
    return rows


def plot(rows):
    font = Path("C:/Windows/Fonts/msyh.ttc")
    if font.exists():
        fontManager.addfont(str(font))
        plt.rcParams["font.family"] = FontProperties(fname=font).get_name()
    else:
        plt.rcParams["font.family"] = ["Noto Sans CJK SC", "DejaVu Sans"]
    fig, axes = plt.subplots(2, 1, figsize=(12.8, 8.6), height_ratios=[3, 5])
    fig.patch.set_facecolor("#f5f7fb")
    fig.subplots_adjust(left=.23, right=.79, top=.81, bottom=.15, hspace=.52)
    fig.text(.05, .945, "DeepSeek-V4.1-Flash · 理论与实测", fontsize=22,
             weight="bold", color="#14253e")
    fig.text(.05, .91, "4 × RTX PRO 6000 Blackwell SE  /  TP4  /  整组 GPU 合计吞吐",
             fontsize=11, color="#495975")
    styles = (
        ("theory", "AISim 理论参考", "#3468ab", "D", -.22),
        ("baseline", "Baseline 实测", "#bd7850", "^", 0),
        ("optimized", "融合版实测", "#07866d", "s", .22),
    )
    for ax, phase in zip(axes, ("Prefill", "Decode")):
        records = [r for r in rows if r["phase"] == phase]
        ax.set_xscale("log")
        values = [r[key] for r in records for key, *_ in styles]
        ax.set_xlim(min(values) / 1.18, max(values) * 1.2)
        ax.set_yticks(range(len(records)), [r["case"] for r in records])
        ax.set_ylim(len(records) - .43, -.57)
        ax.set_title(phase, loc="left", fontsize=13, color="#14253e", pad=10)
        unit = "输入" if phase == "Prefill" else "输出"
        ax.set_xlabel(f"每秒{unit} token 数 · TP4 合计（对数刻度）", labelpad=8, color="#495975")
        candidates = (100, 200, 500, 1000, 1500, 2000, 3000, 15000, 20000, 25000, 30000, 40000)
        ticks = [v for v in candidates if ax.get_xlim()[0] < v < ax.get_xlim()[1]]
        ax.set_xticks(ticks, [f"{v:,}" for v in ticks])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.tick_params(axis="both", length=0, pad=8, labelcolor="#334663")
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e5eaf1")
        for spine in ax.spines.values():
            spine.set_visible(False)
        for i in range(len(records) - 1):
            ax.axhline(i + .5, color="#d5deea", linewidth=.8)
        for key, label, color, marker, offset in styles:
            ax.scatter([r[key] for r in records], [i + offset for i in range(len(records))],
                       label=label, color=color, marker=marker, s=48, zorder=3)
        for x, header, key, fmt in (
            (1.085, "融合版提升", "optimized_vs_baseline_pct", "+.1f"),
            (1.25, "融合 / 理论", "optimized_of_theory_pct", ".1f"),
        ):
            ax.text(x, 1.06, header, transform=ax.transAxes, ha="center", fontsize=10, color="#495975")
            for i, row in enumerate(records):
                ax.text(x, i, f"{row[key]:{fmt}}%", transform=ax.get_yaxis_transform(),
                        ha="center", va="center", fontsize=10, color="#334663")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.045, .88),
               ncol=3, frameon=False, fontsize=10)
    fig.text(.05, .062, "固定 8K 使用各版本独立达标并发。融合版取 C29 独立复验，LIL 仅纳入双方有效的场景。",
             fontsize=10, color="#495975")
    fig.text(.05, .036, "Prefill 理论含大包 INT8 PCIe 流量修正。Decode 理论为原生 AR 参考，未模拟 DSpark。",
             fontsize=10, color="#495975")
    fig.savefig(OUT / f"{OUTPUT_STEM}.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="dsv41-sol-") as work:
        data = compare(Sol(work))
    with (OUT / f"{OUTPUT_STEM}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    plot(data)
