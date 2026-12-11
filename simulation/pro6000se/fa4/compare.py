"""Compare the archived PR #3109 and R15 runs with an AISim SOL-style bound."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager


OUTPUT = Path(__file__).resolve().parent
INPUTS = OUTPUT / "inputs"
BF16 = 467_800_534_963_698
BANDWIDTH = 1_597_000_000_000
AISIM_BANDWIDTH = 1_792_000_000_000
SELECTION = {
    "prefill": [
        ("bfloat16-d64-mha-s512-global", "D64 MHA · 512 · Global"),
        ("bfloat16-d96-mha-s2048-local1024", "D96 MHA · 2K · Local 1024"),
        ("bfloat16-d128-gqa-s2048-global", "D128 GQA · 2K · Global"),
        ("bfloat16-d128-gqa-s8192-causal", "D128 GQA · 8K · Causal"),
        ("bfloat16-d256-gqa-s8192-local1024", "D256 GQA · 8K · Local 1024"),
    ],
    "decode": [
        ("bf16-d64-h32-hk8-b1-dense-uniform512", "D64 · B1 · Dense 512"),
        ("bf16-d64-h32-hk8-b8-dense-uniform4096", "D64 · B8 · Dense 4K"),
        ("bf16-d128-h16-hk4-b32-dense-uniform32768", "D128 · B32 · Dense 32K"),
        ("bf16-d128-h16-hk4-b32-paged256-one_long_short128", "D128 · B32 · Paged tail"),
        ("bf16-d256-h8-hk2-b128-paged256-one_long_short128", "D256 · B128 · Paged tail"),
    ],
}


def sol_work(case, phase):
    batch, h, hk, d = (case[k] for k in ("batch", "h", "hk", "d"))
    if phase == "prefill":
        length = case["length"]
        if case["left"] is not None:
            width = min(length, case["left"] + 1)
            pairs = batch * (length * width - width * (width - 1) // 2)
        elif case["causal"]:
            pairs = batch * length * (length + 1) // 2
        else:
            pairs = batch * length**2
        q_tokens = kv_tokens = batch * length
    else:
        q_tokens = batch * case["query_length"]
        kv_tokens = sum(case["lengths"])
        pairs = case["query_length"] * kv_tokens
    flops = 4 * pairs * h * d
    # Paired BF16 Q/O and K/V tensors plus one FP32 LSE per query and head.
    traffic = 4 * d * (q_tokens * h + kv_tokens * hk) + 4 * q_tokens * h
    return flops, traffic, q_tokens, kv_tokens


def load_results():
    with (INPUTS / "measured.csv").open(newline="", encoding="utf-8-sig") as source:
        observed = {(r["phase"], r["id"]): r for r in csv.DictReader(source)}
    results = []
    for phase, selected in SELECTION.items():
        path = INPUTS / ("forward.json" if phase == "prefill" else "decode.json")
        cases = {c["id"]: c for c in json.loads(path.read_text(encoding="utf-8"))["cases"]}
        for case_id, label in selected:
            c = cases[case_id]
            flops, traffic, q_tokens, kv_tokens = sol_work(c, phase)
            math = flops / BF16 * 1e6
            memory = traffic / BANDWIDTH * 1e6
            sol = max(math, memory)
            baseline = observed[(phase, case_id)]
            assert c["dtype"] == "bfloat16"
            assert int(baseline["matched_clock_samples"]) == 5
            assert baseline["output_match"] == baseline["lse_match"] == "True"
            pr = float(baseline["baseline_mean_us"])
            r15 = float(baseline["candidate_mean_us"])
            results.append(dict(
                phase=phase, label=label, case_id=case_id, batch=c["batch"],
                q_heads=c["h"], kv_heads=c["hk"], head_dim=c["d"],
                q_tokens=q_tokens, valid_kv_tokens=kv_tokens, flops=flops,
                min_bytes=traffic, math_us=math, dram_us=memory,
                sol_us=sol,
                sol_aisim_yaml_bw_us=max(math, traffic / AISIM_BANDWIDTH * 1e6),
                pr3109_us=pr, r15_us=r15, speedup=pr / r15,
                r15_of_theory_pct=100 * sol / r15,
            ))
    return results


def render(results):
    font = Path("C:/Windows/Fonts/msyh.ttc")
    if font.exists():
        fontManager.addfont(str(font))
        plt.rcParams["font.family"] = FontProperties(fname=font).get_name()
    else:
        plt.rcParams["font.family"] = ["Noto Sans CJK SC", "DejaVu Sans"]
    fig, axes = plt.subplots(2, 1, figsize=(13.4, 8.3), sharex=True)
    fig.patch.set_facecolor("#f5f7fb")
    fig.subplots_adjust(left=.26, right=.79, top=.82, bottom=.14, hspace=.49)
    fig.text(.05, .945, "FlashAttention 4 · PR #3109 对比 R15",
             fontsize=23, weight="bold", color="#14253e")
    fig.text(.05, .901, "RTX PRO 6000 Blackwell SE  /  BF16  /  同卡同频 2422 MHz",
             fontsize=11, color="#495975")

    series = [
        ("sol_us", "AISim 理论下界", "#626e80", "D", -.21),
        ("pr3109_us", "PR #3109 实测", "#2b63af", "o", 0),
        ("r15_us", "R15 优化实测", "#07866d", "s", .21),
    ]
    for ax, phase in zip(axes, SELECTION):
        rows = [r for r in results if r["phase"] == phase]
        ax.set_facecolor("#ffffff")
        ax.set_xscale("log")
        ax.set_xlim(.44, 3100)
        ax.set_xticks([1, 3, 10, 30, 100, 300, 1000, 3000])
        ax.set_xticklabels(["1", "3", "10", "30", "100", "300", "1000", "3000"])
        ax.set_yticks(range(5), [r["label"] for r in rows])
        ax.set_ylim(4.65, -.6)
        ax.set_title("Prefill / forward" if phase == "prefill" else "Decode / Q=1",
                     loc="left", fontsize=14, color="#14253e", pad=10)
        ax.grid(axis="x", color="#e5eaf1")
        ax.set_axisbelow(True)
        for boundary in range(len(rows) - 1):
            ax.axhline(boundary + .5, color="#d5deea", linewidth=.8, zorder=2)
        ax.tick_params(axis="both", length=0, pad=9, labelcolor="#334663")
        for spine in ax.spines.values():
            spine.set_visible(False)
        for key, title, color, marker, offset in series:
            ax.scatter([r[key] for r in rows], [i + offset for i in range(5)],
                       c=color, marker=marker, s=49, zorder=3, label=title)
        for x, header, column, fmt, suffix in (
            (1.08, "R15 加速", "speedup", ".2f", "×"),
            (1.26, "R15 / 理论性能", "r15_of_theory_pct", ".1f", "%"),
        ):
            ax.text(x, 1.02, header, transform=ax.transAxes, ha="center", fontsize=10, color="#495975")
            for i, row in enumerate(rows):
                ax.text(x, i, f"{row[column]:{fmt}}{suffix}", transform=ax.get_yaxis_transform(),
                        ha="center", va="center", color="#075c50", fontsize=11)
    axes[1].set_xlabel("每次调用耗时（µs，对数坐标）", color="#495975", labelpad=12)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(.88, .887),
               ncol=3, frameon=False, fontsize=10)
    fig.text(.05, .054, "Paged tail = 1 条 32K + 其余 128 token。实测每方案 5 次取均值，计时前冲刷 L2。",
             fontsize=10, color="#495975")
    fig.text(.05, .028, "R15 / 理论性能 = 理论耗时 ÷ R15 实测耗时。同一算例的性能与耗时成反比。",
             fontsize=10, color="#495975")
    fig.savefig(OUTPUT / "fa4-pr3109-vs-r15.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    rows = load_results()
    with (OUTPUT / "fa4-pr3109-vs-r15.csv").open("w", newline="", encoding="utf-8-sig") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    render(rows)
