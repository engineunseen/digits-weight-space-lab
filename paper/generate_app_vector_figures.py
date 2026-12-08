"""Extract core benchmark histograms and mechanistic weights from the app & frozen
Float32 checkpoints into independent, publication-grade Swiss Editorial vector figures:
  - fig4_domain_histogram.{pdf,png}   (Naive Control v2 vs Base CNN + 8-Slot Histogram)
  - fig5_mechanistic_weights.{pdf,png} (Conv1 16x(3x3) Filters + Delta-W_head Surgery Heatmaps)
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

PAPER_DIR = Path(__file__).resolve().parent
REPO_ROOT = PAPER_DIR.parent
FIG_DIR = PAPER_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "#05080f",
    "axes.linewidth": 1.1,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

INK = "#05080f"
RED = "#F0402A"
BLUE = "#0284c7"
GREEN = "#059669"
VIOLET = "#7c3aed"
SLATE = "#475569"
GRID = "#cbd5e1"


def decode_layer(ckpt: dict, name: str) -> np.ndarray:
    layer = ckpt["layers"][name]
    raw = base64.b64decode(layer["data_b64"])
    arr = np.frombuffer(raw, dtype=np.float32).reshape(layer["shape"])
    return arr.copy()


def build_fig4_domain_histogram() -> None:
    fig = plt.figure(figsize=(11.6, 4.55), dpi=300, facecolor="#ffffff")
    gs = GridSpec(1, 2, width_ratios=[0.95, 1.45], wspace=0.22, left=0.098, right=0.985, top=0.79, bottom=0.22)

    fig.text(0.035, 0.935, "FIG. 04", fontsize=11.5, fontweight="bold", color=RED, family="monospace")
    fig.text(0.105, 0.935, "MULTI-DOMAIN BASELINE HARDENING & 8-SLOT BENCHMARK PROGRESSION HISTOGRAM",
             fontsize=11, fontweight="bold", color=INK)
    fig.text(0.035, 0.885,
             "Evaluated from verified benchmark logs (results.json & slot8b_multidomain_cwsr_qp_results.json: 4×10k geometric domains, n=48 R_test, n=10k MNIST, n=1k Blind OOD).",
             fontsize=8.1, color=SLATE)

    # --- Panel A: Naive Control (v2) vs Base CNN (v3) ---
    ax1 = fig.add_subplot(gs[0, 0])
    domains = ["Clean", "Narrow", "Squashed", "Rot ±45°", "Thick", "Blind OOD"]
    naive_v2 = [98.5, 68.4, 57.1, 36.0, 86.6, 16.3]
    base_v3  = [96.7, 95.7, 93.2, 92.2, 89.5, 88.8]

    y = np.arange(len(domains))
    h = 0.36
    ax1.barh(y + h/2, naive_v2, height=h, color="#94a3b8", edgecolor=INK, linewidth=0.7, label="Naive Control (v2, 35k)")
    ax1.barh(y - h/2, base_v3,  height=h, color=INK, edgecolor=INK, linewidth=0.7, label="1. Base CNN (v3, 77.6k)")

    for i, (nv, bv) in enumerate(zip(naive_v2, base_v3)):
        ax1.text(nv + 1.2, i + h/2, f"{nv:.1f}%", va="center", ha="left", fontsize=7.2, color=SLATE, family="monospace")
        c = RED if domains[i] in ("Rot ±45°", "Blind OOD") else INK
        ax1.text(bv + 1.2, i - h/2, f"{bv:.1f}%", va="center", ha="left", fontsize=7.4, fontweight="bold", color=c, family="monospace")

    ax1.set_yticks(y)
    ax1.set_yticklabels(domains, fontsize=8.3, fontweight="bold", color=INK)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 114)
    ax1.set_xlabel("Accuracy / Top-1 OOD Rejection (%)", fontsize=8.5, fontweight="bold", color=INK)
    ax1.set_title("(A) HARDENED BASE CNN vs. NAIVE CONTROL", fontsize=8.8, fontweight="bold", color=INK, loc="left", pad=8)
    ax1.grid(axis="x", linestyle=":", color=GRID, linewidth=0.8)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.18), ncol=2, fontsize=7.2, frameon=True, facecolor="#f8fafc", edgecolor=INK)

    # --- Panel B: 8-Slot Progression Histogram (STRICT 1..8 ORDER matching Live Stand 1..7 + Distilled Slot 8) ---
    ax2 = fig.add_subplot(gs[0, 1])
    labels = ["1. Base", "2. H2", "3. Int1", "4. Int4+", "5. CWSR", "6. +16", "7. SGD", "8. QP*"]
    r_test = [10.4, 56.3, 60.4, 68.8, 50.0, 75.0, 83.3, 68.8]
    mnist  = [96.7, 97.4, 96.3, 96.3, 95.9, 96.9, 97.0, 96.2]
    ood    = [88.8, 52.9, 57.7, 65.8, 85.7, 87.2, 81.6, 85.7]

    x = np.arange(len(labels))
    w = 0.26
    b1 = ax2.bar(x - w, r_test, width=w, color=GREEN, edgecolor=INK, linewidth=0.7, label="R_test (n=48)")
    b2 = ax2.bar(x,     mnist,  width=w, color="#38bdf8", edgecolor=INK, linewidth=0.7, label="MNIST 10k")
    b3 = ax2.bar(x + w, ood,    width=w, color="#a78bfa", edgecolor=INK, linewidth=0.7, label="Blind OOD (n=1k)")

    # Highlight Slot 8 (index 7) with subtle red background band and dividers matching 1..7 live stand
    ax2.axvspan(6.52, 7.48, color="#fef2f2", zorder=0)
    ax2.axvline(4.50, color=SLATE, linestyle=":", linewidth=0.9, alpha=0.8)
    ax2.axvline(6.50, color=RED, linestyle="--", linewidth=1.1, alpha=0.85)
    ax2.text(2.00, 108.5, "STAGE A: 0-SGD (1–5)", ha="center", fontsize=7.1, fontweight="bold", color=INK, family="monospace")
    ax2.text(5.50, 108.5, "STAGE B (6–7)", ha="center", fontsize=7.1, fontweight="bold", color=SLATE, family="monospace")
    ax2.text(7.00, 108.5, "0-SGD", ha="center", fontsize=7.1, fontweight="bold", color=RED, family="monospace")

    for i in range(len(labels)):
        ax2.text(x[i] - w, r_test[i] + 1.4, f"{r_test[i]:.1f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold",
                 color=RED if i == 7 else INK, family="monospace", rotation=90)
        ax2.text(x[i] + w, ood[i] + 1.4, f"{ood[i]:.1f}", ha="center", va="bottom", fontsize=6.3, color=SLATE, family="monospace", rotation=90)

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.8, fontweight="bold", color=INK)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Accuracy / OOD Rejection (%)", fontsize=8.5, fontweight="bold", color=INK)
    ax2.set_title("(B) COMPLETE 8-SLOT BENCHMARK PROGRESSION (R_test · MNIST · BLIND OOD)", fontsize=8.8, fontweight="bold", color=INK, loc="left", pad=8)
    ax2.grid(axis="y", linestyle=":", color=GRID, linewidth=0.8)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.50, -0.18), ncol=3, fontsize=7.3, frameon=True, facecolor="#f8fafc", edgecolor=INK)

    for ext in ("pdf", "png"):
        out = FIG_DIR / f"fig4_domain_histogram.{ext}"
        fig.savefig(out, dpi=300, facecolor="#ffffff")
    plt.close(fig)
    print("Saved fig4_domain_histogram.{pdf,png}")


def build_fig5_mechanistic_weights() -> None:
    base = json.loads((REPO_ROOT / "public/weights/v3_reference_cnn.json").read_text(encoding="utf-8"))
    int4 = json.loads((REPO_ROOT / "public/weights/v3_r_llm_interactive_plus.json").read_text(encoding="utf-8"))
    qp8  = json.loads((REPO_ROOT / "experiment_v3/v3_r_cwsr_qp_md.json").read_text(encoding="utf-8"))

    conv1W = decode_layer(base, "conv1W")  # (16, 1, 3, 3)
    conv1b = decode_layer(base, "conv1b")  # (16,)
    w0 = decode_layer(base, "headW")       # (11, 96)
    w4 = decode_layer(int4, "headW")
    w8 = decode_layer(qp8, "headW")

    dW4 = w4 - w0
    dW8 = w8 - w0

    fig = plt.figure(figsize=(11.6, 4.9), dpi=300, facecolor="#ffffff")
    fig.text(0.045, 0.942, "FIG. 06", fontsize=11.5, fontweight="bold", color=RED, family="monospace")
    fig.text(0.115, 0.942, "MECHANISTIC WEIGHT INSPECTION: FROZEN CONV1 FILTERS & ΔW_head SYNAPSE SURGERY MAPS",
             fontsize=10.8, fontweight="bold", color=INK)
    fig.text(0.045, 0.895,
             "Decoded directly from frozen Float32 checkpoints (v3_reference_cnn.json, v3_r_llm_interactive_plus.json, v3_r_cwsr_qp_md.json). Red ticks mark top OOD-selective neurons.",
             fontsize=8.1, color=SLATE)

    # Left: 4x4 grid of 16 Conv1 3x3 kernels
    gs_left = GridSpec(4, 4, left=0.045, right=0.33, top=0.795, bottom=0.10, wspace=0.18, hspace=0.38)
    fig.text(0.045, 0.848, "(A) FROZEN CONV1 3×3 FILTERS (16 CHANNELS)", fontsize=8.4, fontweight="bold", color=INK)
    vmax_c = float(np.max(np.abs(conv1W)))
    for k in range(16):
        ax = fig.add_subplot(gs_left[k // 4, k % 4])
        ax.imshow(conv1W[k, 0], cmap="RdBu_r", vmin=-vmax_c, vmax=vmax_c, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"f{k} ({conv1b[k]:+.2f})", fontsize=6.4, family="monospace", pad=2, color=INK)
        for sp in ax.spines.values():
            sp.set_edgecolor(INK)
            sp.set_linewidth(0.7)

    # Right: 2 stacked heatmaps of dW_head (11 x 96) for Slot 4+ vs Slot 8 CWSR-QP
    gs_right = GridSpec(2, 1, left=0.39, right=0.905, top=0.805, bottom=0.11, hspace=0.38)
    vmax_w = max(float(np.max(np.abs(dW4))), float(np.max(np.abs(dW8))), 0.45)
    ood_units = [8, 13, 16, 17, 31, 35, 41, 48, 61, 65]
    class_labels = [str(i) for i in range(10)] + ["OOD"]

    for idx, (mat, title, nnz) in enumerate([
        (dW4, "(B) SLOT 4+ INTERACTIVE LLM · ΔW_head (117w · 68.8% R_test · 65.8% OOD)", int(np.sum(np.abs(dW4) > 1e-6))),
        (dW8, "(C) SLOT 8 ASYMMETRIC CWSR-QP · ΔW_head (453w · 68.8% R_test · 85.7% OOD · 88.2% Rot ±45°)", int(np.sum(np.abs(dW8) > 1e-6))),
    ]):
        ax = fig.add_subplot(gs_right[idx, 0])
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax_w, vmax=vmax_w, aspect="auto", interpolation="nearest")
        for u in ood_units:
            ax.axvline(u, color=RED, linestyle=":", linewidth=0.75, alpha=0.75)
        ax.set_yticks(range(11))
        ax.set_yticklabels(class_labels, fontsize=6.6, family="monospace", color=INK)
        ax.set_xticks([0, 15, 31, 47, 63, 79, 95])
        ax.set_xticklabels([f"h{i}" for i in [0, 15, 31, 47, 63, 79, 95]], fontsize=7.0, family="monospace")
        ax.set_title(title, fontsize=7.8, fontweight="bold", color=RED if idx == 1 else INK, loc="left", pad=4)
        if idx == 1:
            ax.set_xlabel("Frozen FC1 Hidden Unit Index (h0 … h95)  |  Red dotted lines = top Γ_OOD-protected OOD detectors",
                          fontsize=7.6, color=INK)

    cax = fig.add_axes([0.918, 0.11, 0.013, 0.695])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=7.0)
    cb.set_label("ΔW_head (Float32)", fontsize=7.5, fontweight="bold", color=INK)

    for ext in ("pdf", "png"):
        out = FIG_DIR / f"fig5_mechanistic_weights.{ext}"
        fig.savefig(out, dpi=300, facecolor="#ffffff")
    plt.close(fig)
    print(f"Saved fig5_mechanistic_weights.{{pdf,png}} (dW4 nnz={int(np.sum(np.abs(dW4)>1e-6))}, dW8 nnz={int(np.sum(np.abs(dW8)>1e-6))})")


if __name__ == "__main__":
    build_fig4_domain_histogram()
    build_fig5_mechanistic_weights()
