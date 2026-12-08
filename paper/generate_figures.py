"""Generate Swiss Editorial Style publication figures (PDF + 300 DPI PNG) for all 8 slots.

Reads strictly from frozen repository artifacts + Slot 8 CWSR-QP output:
  - ../results.json
  - ../experiment_v3/slot8_cwsr_qp_results.json
  - ../experiment_v3/v3_r_cwsr_qp.json (for exact Slot 8 predictions on the 8 preview samples)
  - ../src/data/paper_rtest_preview.json

Design standard: Swiss Editorial / ATDIGIT high-contrast style
  - Stark #05080f black frames (0px sharp corners), #ffffff pure white background
  - Signal red #F0402A, deep cobalt #0284c7, emerald #059669, violet #6d28d9
  - Large, crystal-clear tabular typography (zero cramped badges)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Swiss Editorial Typography
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "axes.labelweight": "bold",
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.edgecolor": "#05080f",
        "axes.linewidth": 1.3,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    }
)

RESULTS = json.loads((REPO_ROOT / "results.json").read_text(encoding="utf-8"))
MODELS = dict(RESULTS["repairRChallenge"]["models"])
SLOT8 = json.loads((REPO_ROOT / "experiment_v3/slot8b_multidomain_cwsr_qp_results.json").read_text(encoding="utf-8"))
MODELS["exp_cwsr_qp"] = SLOT8
PREVIEW = json.loads((REPO_ROOT / "src/data/paper_rtest_preview.json").read_text(encoding="utf-8"))

# Strict 1..8 numerical order matching the live stand (Slots 1-7) followed by Distilled Slot 8 (CWSR-QP)
ORDER = [
    ("baseline", "1. Base", "#475569"),
    ("exp_llm_direct", "2. H2", "#d97706"),
    ("exp_llm_interactive", "3. Int1", "#ea580c"),
    ("exp_llm_interactive_plus", "4. Int4+", "#0284c7"),
    ("exp_cwsr", "5. CWSR", "#6d28d9"),
    ("exp_growth", "6. +16", "#059669"),
    ("exp_sgd", "7. SGD", "#05080f"),
    ("exp_cwsr_qp", "8. CWSR-QP", "#F0402A"),
]


def hex64_to_array(hex64: str) -> np.ndarray:
    arr = np.array([int(ch, 16) / 15.0 for ch in hex64[:4096]], dtype=np.float32)
    return arr.reshape(64, 64)


def make_fig1_rtest_grid() -> None:
    """Figure 2 (Swiss Editorial Style): 3x4 grid of 12 diverse held-out R_test samples (3 per block b1-b4)."""
    all48 = json.loads((REPO_ROOT / "paper/all_48_rtest.json").read_text(encoding="utf-8"))
    by_idx = {it["idx"]: it for it in all48}
    selected_ids = [1, 7, 11, 16, 19, 20, 24, 28, 30, 36, 41, 43]
    items = [by_idx[i] for i in selected_ids]

    fig = plt.figure(figsize=(11.4, 8.2), facecolor="#ffffff")
    gs = fig.add_gridspec(3, 4, wspace=0.14, hspace=0.20, left=0.015, right=0.985, top=0.895, bottom=0.02)

    tracked = [
        ("base", "1.BASE"),
        ("h2", "2.H2"),
        ("int1", "3.INT1"),
        ("int4", "4.INT4+"),
        ("cwsr", "5.CWSR"),
        ("grow", "6.+16"),
        ("sgd", "7.SGD"),
        ("qp8", "8.QP8"),
    ]

    for idx, item in enumerate(items):
        r, c = divmod(idx, 4)
        ax = fig.add_subplot(gs[r, c])
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")

        ax.add_patch(
            mpatches.Rectangle((0.05, 0.05), 9.90, 9.90, linewidth=1.4, edgecolor="#05080f", facecolor="#ffffff")
        )
        ax.add_patch(
            mpatches.Rectangle((0.05, 8.25), 9.90, 1.70, linewidth=0, facecolor="#05080f")
        )
        true_lbl = item["trueLabel"]
        true_str = "OOD" if true_lbl == 10 else str(true_lbl)
        ax.text(0.42, 9.10, f"#{item['idx']:02d} {item['slotId'].upper()}", ha="left", va="center", fontsize=8.3, fontweight="bold", family="monospace", color="#ffffff")
        ax.text(9.58, 9.10, f"TRUE:{true_str}", ha="right", va="center", fontsize=8.8, fontweight="bold", family="monospace", color="#F0402A" if true_lbl == 10 else "#3dff8f")

        img = hex64_to_array(item["hex64"])
        inset = ax.inset_axes([0.04, 0.14, 0.43, 0.62])
        inset.imshow(img, cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
        inset.set_xticks([])
        inset.set_yticks([])
        for sp in inset.spines.values():
            sp.set_edgecolor("#05080f")
            sp.set_linewidth(1.3)

        y_top = 7.72
        row_h = 0.96
        for m_i, (m_key, m_lbl) in enumerate(tracked):
            pred = item["preds"][m_key]
            ok = pred == true_lbl
            p_str = "OOD" if pred == 10 else str(pred)
            yc = y_top - m_i * row_h

            if m_i > 0:
                ax.plot([4.95, 9.65], [yc + row_h * 0.5, yc + row_h * 0.5], color="#e2e8f0", lw=0.6)

            bar_col = "#059669" if ok else "#F0402A"
            ax.add_patch(mpatches.Rectangle((4.95, yc - 0.30), 0.26, 0.60, linewidth=0, facecolor=bar_col))
            lbl_col = "#F0402A" if m_key == "qp8" else "#05080f"
            ax.text(5.36, yc, m_lbl, ha="left", va="center", fontsize=7.4, fontweight="bold", family="monospace", color=lbl_col)
            ax.text(9.58, yc, p_str, ha="right", va="center", fontsize=8.1, fontweight="bold", family="monospace", color=bar_col)

    fig.text(0.015, 0.962, "FIG. 02", fontsize=10.5, fontweight="bold", family="monospace", color="#F0402A")
    fig.text(
        0.095,
        0.962,
        "TWELVE DIVERSE HELD-OUT R_test SAMPLES (b1–b4, DIGITS 0–9 + OOD) · ALL 8 MODELS IN STRICT 1–8 ORDER",
        fontsize=10.1,
        fontweight="bold",
        color="#05080f",
    )
    fig.text(
        0.015,
        0.928,
        "Green = exact match; Red = error. Three samples per block (b1–b4), strict 1–8 order matching the live stand (1–7) + distilled Slot 8 (8.QP8). Note #20 (only 0-SGD win: 8.QP8) and #24 (OOD kept vs 2.H2/7.SGD).",
        fontsize=7.6,
        color="#334155",
    )
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"fig1_rtest_grid.{ext}")
    plt.close(fig)


def make_fig2_pareto_ood() -> None:
    """Figure 2 (Swiss Editorial Style): Pareto frontier & Blind OOD Safety vs Utility (ALL 8 SLOTS)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.7), facecolor="#ffffff")
    fig.subplots_adjust(left=0.065, right=0.985, top=0.80, bottom=0.14, wspace=0.22)

    # --- Panel (a): R_test vs log10(1 + ||dW||_0) ---
    xs, ys, yerr_lo, yerr_hi = [], [], [], []
    for mid, lbl, col in ORDER:
        m = MODELS[mid]
        x = math.log10(1 + m["changedWeights"])
        acc = m["rTest"]["accuracy"] * 100.0
        lo, hi = m["rTest"]["wilson95"]
        xs.append(x)
        ys.append(acc)
        yerr_lo.append(acc - lo * 100.0)
        yerr_hi.append(hi * 100.0 - acc)

    # Connect 0-SGD Interactive trajectory: Base(0) -> H2(1) -> Int1(2) -> Int4+(3)
    ax1.plot([xs[i] for i in (0, 1, 2, 3)], [ys[i] for i in (0, 1, 2, 3)], linestyle="--", color="#0284c7", linewidth=1.6, zorder=2, label="0-SGD Interactive Dialogue")
    # Connect pure-math CWSR -> CWSR-QP jump: CWSR(4) -> CWSR-QP(7)
    ax1.annotate(
        "",
        xy=(xs[7], ys[7] - 1.5),
        xytext=(xs[4], ys[4] + 1.5),
        arrowprops=dict(arrowstyle="->", color="#F0402A", lw=2.0),
        zorder=3,
    )
    # Connect Stage B ceilings: Int4+(3) -> +16(5) -> SGD(6)
    ax1.plot([xs[i] for i in (3, 5, 6)], [ys[i] for i in (3, 5, 6)], linestyle=":", color="#05080f", linewidth=1.4, zorder=2, label="Stage B (+16 Growth / SGD)")

    for i, (mid, lbl, col) in enumerate(ORDER):
        is_star = mid == "exp_cwsr_qp"
        is_key = mid in ("exp_llm_interactive_plus", "exp_sgd", "exp_cwsr_qp")
        marker = "*" if is_star else ("D" if mid == "exp_llm_interactive_plus" else ("s" if mid == "exp_sgd" else "o"))
        ms = 12.5 if is_star else (8.5 if is_key else 6.8)
        ax1.errorbar(
            xs[i],
            ys[i],
            yerr=[[yerr_lo[i]], [yerr_hi[i]]],
            fmt=marker,
            color=col,
            ecolor=col,
            elinewidth=1.1,
            capsize=3.0,
            markersize=ms,
            markeredgecolor="#05080f",
            markeredgewidth=0.9,
            zorder=5 if is_star else 4,
        )

    offsets_a = {
        "baseline": (8, 8, "left"),
        "exp_llm_direct": (-9, -15, "right"),
        "exp_llm_interactive": (-9, 10, "right"),
        "exp_llm_interactive_plus": (-9, 16, "right"),
        "exp_cwsr": (9, -12, "left"),
        "exp_cwsr_qp": (0, 34, "center"),
        "exp_growth": (6, -26, "left"),
        "exp_sgd": (-6, 19, "right"),
    }
    for i, (mid, lbl, col) in enumerate(ORDER):
        dx, dy, ha = offsets_a[mid]
        m = MODELS[mid]
        sub = ""
        if mid == "exp_llm_interactive_plus":
            sub = "\n(117w, LLM)"
        elif mid == "exp_cwsr_qp":
            sub = "\n(453w, 0 LLM)"
        elif mid == "exp_cwsr":
            sub = "\n(52 ms)"
        elif mid == "exp_growth":
            sub = "\n(12,480w)"
        elif mid == "exp_sgd":
            sub = "\n(68,971w)"
        ax1.annotate(
            f"{lbl}: {(ys[i] + 1e-9):.1f}%{sub}",
            xy=(xs[i], ys[i]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=7.8,
            fontweight="bold" if mid in ("exp_llm_interactive_plus", "exp_cwsr_qp", "exp_sgd") else "normal",
            color="#F0402A" if mid == "exp_cwsr_qp" else "#05080f",
        )

    ax1.set_xlim(-0.25, 5.25)
    ax1.set_ylim(0, 104)
    ax1.set_xticks([0, 1, 2, 3, 4, 5])
    ax1.set_xticklabels(["0", "$10^1$", "$10^2$", "$10^3$", "$10^4$", "$10^5$"])
    ax1.set_xlabel("EDITED WEIGHTS $\\|\\Delta W\\|_0$ (LOG SCALE)")
    ax1.set_ylabel("HELD-OUT $R_{\\mathrm{test}}$ ACCURACY (%)")
    ax1.set_title("(A) PARAMETER-EFFICIENCY PARETO FRONTIER", loc="left", pad=8)
    ax1.grid(True, linestyle="-", alpha=0.14, color="#05080f")
    ax1.legend(loc="lower right", frameon=True, facecolor="#ffffff", edgecolor="#05080f", fancybox=False)

    # --- Panel (b): Blind OOD (%) vs R_test (%) ---
    ax2.add_patch(mpatches.Rectangle((65, 82), 35, 14, linewidth=0, facecolor="#dcfce7", alpha=0.55, zorder=0))
    ax2.text(98.5, 94.5, "HIGH-UTILITY & HIGH-OOD ZONE", ha="right", va="top", fontsize=7.6, fontweight="bold", family="monospace", color="#065f46")

    # Arrow from Slot 5 CWSR -> Slot 8 CWSR-QP (PROVEN +18.8 pp jump with OOD preserved!)
    x5 = MODELS["exp_cwsr"]["rTest"]["accuracy"] * 100.0
    y5 = MODELS["exp_cwsr"]["domainMetrics"]["blindOod"] * 100.0
    x8 = MODELS["exp_cwsr_qp"]["rTest"]["accuracy"] * 100.0
    y8 = MODELS["exp_cwsr_qp"]["domainMetrics"]["blindOod"] * 100.0
    ax2.annotate(
        "",
        xy=(x8 - 2.0, y8),
        xytext=(x5 + 2.0, y5),
        arrowprops=dict(arrowstyle="->", color="#F0402A", lw=2.2),
        zorder=3,
    )
    ax2.text(59.4, 88.0, "+18.8 pp\n(0 LLM)", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#F0402A")

    for mid, lbl, col in ORDER:
        m = MODELS[mid]
        rx = m["rTest"]["accuracy"] * 100.0
        oy = m["domainMetrics"]["blindOod"] * 100.0
        is_star = mid == "exp_cwsr_qp"
        is_key = mid in ("exp_llm_interactive_plus", "exp_sgd", "exp_cwsr_qp")
        marker = "*" if is_star else ("D" if mid == "exp_llm_interactive_plus" else ("s" if mid == "exp_sgd" else "o"))
        ms = 13.0 if is_star else (8.5 if is_key else 6.8)
        ax2.plot(rx, oy, marker=marker, color=col, markersize=ms, markeredgecolor="#05080f", markeredgewidth=0.9, zorder=5 if is_star else 4)

    offsets_b = {
        "baseline": (8, 4, "left"),
        "exp_llm_direct": (8, -5, "left"),
        "exp_llm_interactive": (8, -3, "left"),
        "exp_llm_interactive_plus": (8, -4, "left"),
        "exp_cwsr": (-8, -15, "right"),
        "exp_cwsr_qp": (0, -19, "center"),
        "exp_growth": (6, 9, "left"),
        "exp_sgd": (0, -16, "center"),
    }
    for mid, lbl, col in ORDER:
        m = MODELS[mid]
        rx = m["rTest"]["accuracy"] * 100.0
        oy = m["domainMetrics"]["blindOod"] * 100.0
        dx, dy, ha = offsets_b[mid]
        ax2.annotate(
            f"{lbl} ({oy:.1f}%)",
            xy=(rx, oy),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=7.8,
            fontweight="bold" if mid in ("exp_cwsr_qp", "exp_llm_interactive_plus", "exp_growth", "exp_sgd") else "normal",
            color="#F0402A" if mid == "exp_cwsr_qp" else "#05080f",
        )

    ax2.set_xlim(2, 100)
    ax2.set_ylim(45, 96)
    ax2.set_xlabel("HELD-OUT $R_{\\mathrm{test}}$ ACCURACY (%)")
    ax2.set_ylabel("BLIND OOD REJECTION (%) ($n=1{,}000$)")
    ax2.set_title("(B) BLIND OOD SAFETY VS. REPAIR UTILITY", loc="left", pad=8)
    ax2.grid(True, linestyle="-", alpha=0.14, color="#05080f")

    fig.text(0.065, 0.945, "FIG. 03", fontsize=10.5, fontweight="bold", family="monospace", color="#F0402A")
    fig.text(
        0.145,
        0.945,
        "PARETO FRONTIER & BLIND OOD SAFETY–UTILITY TRADE-OFF (ALL 8 SLOTS)",
        fontsize=10.8,
        fontweight="bold",
        color="#05080f",
    )
    fig.text(
        0.065,
        0.895,
        "Deterministic Slot 8 (CWSR-QP, red star) matches Human–LLM Slot 4+ (68.8%, +28/−0) while retaining 85.7% Blind OOD (+19.9 pp over Slot 4+, +4.1 pp over Full SGD).",
        fontsize=8.5,
        color="#334155",
    )
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"fig2_pareto_ood.{ext}")
    plt.close(fig)


def make_fig3_blocks_decomposition() -> None:
    """Figure 3 (Swiss Editorial Style): Per-block b1-b4 trajectories (8 slots) & Structural Decomposition."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6), facecolor="#ffffff", gridspec_kw={"width_ratios": [1.4, 1.0]})
    fig.subplots_adjust(left=0.065, right=0.985, top=0.80, bottom=0.17, wspace=0.22)

    # --- Panel (a): Per-block b1..b4 across all 8 slots ---
    x_pos = np.arange(len(ORDER))
    short_ticks = [lbl for _, lbl, _ in ORDER]
    blocks = [
        ("b1", "b1: Crisp dashed (n=11)", "#059669", "o"),
        ("b2", "b2: Faint dash (n=12)", "#0284c7", "s"),
        ("b3", "b3: Freehand (n=12)", "#6d28d9", "^"),
        ("b4", "b4: Bare angular (n=13)", "#F0402A", "D"),
    ]
    for bkey, blbl, bcol, bmark in blocks:
        vals = [MODELS[mid]["rTest"]["perBlock"][bkey]["accuracy"] * 100.0 for mid, _, _ in ORDER]
        ax1.plot(x_pos, vals, marker=bmark, color=bcol, linewidth=2.0, markersize=5.8, markeredgecolor="#05080f", markeredgewidth=0.6, label=blbl, zorder=3)

    # Strict 1..8 dividers: Live Stand 1..5 (0-SGD) | 6..7 (Stage B Grad) | 8 (Distilled 0-SGD CWSR-QP)
    ax1.axvline(4.5, color="#475569", linestyle="--", linewidth=1.1)
    ax1.axvline(6.5, color="#F0402A", linestyle="--", linewidth=1.4)
    ax1.text(2.0, 106.0, "STAGE A: 0-SGD (1–5)", ha="center", va="top", fontsize=7.3, fontweight="bold", family="monospace", color="#05080f")
    ax1.text(5.5, 106.0, "STAGE B", ha="center", va="top", fontsize=7.3, fontweight="bold", family="monospace", color="#475569")
    ax1.text(7.0, 106.0, "DISTILLED", ha="center", va="top", fontsize=7.0, fontweight="bold", family="monospace", color="#F0402A")

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(short_ticks, rotation=20, ha="right", fontweight="bold")
    ax1.set_ylim(0, 110)
    ax1.set_ylabel("PER-BLOCK $R_{\\mathrm{test}}$ ACCURACY (%)")
    ax1.set_title("(A) PER-BLOCK PROGRESSION ACROSS SLOTS 1–8", loc="left", pad=8)
    ax1.grid(True, axis="y", linestyle="-", alpha=0.14, color="#05080f")
    ax1.legend(loc="lower right", frameon=True, facecolor="#ffffff", edgecolor="#05080f", fancybox=False, ncol=2, fontsize=7.3)

    # --- Panel (b): Structural Failure Decomposition Waterfall ---
    stages = [
        "BASE\nCNN",
        "+W_head\n(0 SGD)",
        "+FC1\n(+16)",
        "+Conv1–3\n(SGD)",
        "RESIDUAL\nERRORS",
    ]
    base_val = MODELS["baseline"]["rTest"]["accuracy"] * 100.0
    head_val = MODELS["exp_cwsr_qp"]["rTest"]["accuracy"] * 100.0  # 68.75% (matched by both Slot 4+ & Slot 8!)
    grow_val = MODELS["exp_growth"]["rTest"]["accuracy"] * 100.0
    sgd_val = MODELS["exp_sgd"]["rTest"]["accuracy"] * 100.0

    deltas = [base_val, head_val - base_val, grow_val - head_val, sgd_val - grow_val, 100.0 - sgd_val]
    bottoms = [0.0, base_val, head_val, grow_val, sgd_val]
    bar_colors = ["#475569", "#F0402A", "#059669", "#05080f", "#e2e8f0"]

    bars = ax2.bar(np.arange(len(stages)), deltas, bottom=bottoms, color=bar_colors, edgecolor="#05080f", linewidth=1.2, width=0.66, zorder=3)
    for idx_b, (b_rect, d_val, bot) in enumerate(zip(bars, deltas, bottoms)):
        label_txt = f"{d_val:.1f}%" if idx_b in (0, 4) else f"+{d_val:.1f} pp"
        y_txt = bot + d_val / 2.0 if d_val >= 14 else bot + d_val + 2.5
        t_col = "#ffffff" if (idx_b in (0, 1) and d_val >= 14) else "#05080f"
        ax2.text(
            b_rect.get_x() + b_rect.get_width() / 2.0,
            y_txt,
            label_txt,
            ha="center",
            va="center" if d_val >= 14 else "bottom",
            fontsize=8.2,
            fontweight="bold",
            family="monospace",
            color=t_col,
        )

    for y_ref in (head_val, grow_val, sgd_val):
        ax2.axhline(y_ref, color="#64748b", linestyle=":", linewidth=0.9, zorder=1)

    ax2.set_xticks(np.arange(len(stages)))
    ax2.set_xticklabels(stages, fontsize=7.8, fontweight="bold")
    ax2.set_ylim(0, 110)
    ax2.set_ylabel("CUMULATIVE $R_{\\mathrm{test}}$ ACCURACY (%)")
    ax2.set_title("(B) EXACT FAILURE-GAP DECOMPOSITION", loc="left", pad=8)
    ax2.grid(True, axis="y", linestyle="-", alpha=0.14, color="#05080f")

    fig.text(0.065, 0.945, "FIG. 05", fontsize=10.5, fontweight="bold", family="monospace", color="#F0402A")
    fig.text(
        0.145,
        0.945,
        "PER-BLOCK TRAJECTORIES & STRUCTURAL DECOMPOSITION (10.4% → 83.3%)",
        fontsize=10.8,
        fontweight="bold",
        color="#05080f",
    )
    fig.text(
        0.065,
        0.895,
        "80% of Full SGD's net recovery (+58.3 pp) resides in linear head W_head (achieved at 0 SGD by both Interactive 4+ and pure-math Slot 8 CWSR-QP).",
        fontsize=8.5,
        color="#334155",
    )
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"fig3_blocks_decomposition.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_rtest_grid()
    make_fig2_pareto_ood()
    make_fig3_blocks_decomposition()
    print("Generated all 3 Swiss Editorial figures (8 slots, PDF + PNG) in:", OUT_DIR)
