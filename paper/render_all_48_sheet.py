"""Render numbered contact sheet (#01..#48) of ALL 48 R_test samples with Slot 8 QP8 predictions."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

PAPER_DIR = Path(__file__).resolve().parent
DATA = json.loads((PAPER_DIR / "all_48_rtest.json").read_text(encoding="utf-8"))
OUT = PAPER_DIR / "figures" / "all_48_rtest_contact_sheet.png"

fig, axes = plt.subplots(6, 8, figsize=(16.0, 12.6), facecolor="#ffffff")
fig.subplots_adjust(left=0.015, right=0.985, top=0.925, bottom=0.015, wspace=0.14, hspace=0.34)

for i, item in enumerate(DATA[:48]):
    r, c = divmod(i, 8)
    ax = axes[r, c]
    img = np.array([int(ch, 16) / 15.0 for ch in item["hex64"][:4096]], dtype=np.float32).reshape(64, 64)
    ax.imshow(img, cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#05080f")
        sp.set_linewidth(1.2)

    t = item["trueLabel"]
    t_str = "OOD" if t == 10 else str(t)
    p = item["preds"]
    f = lambda v: "O" if v == 10 else str(v)

    ax.set_title(
        f"#{item['idx']:02d} {item['slotId']} (T:{t_str})",
        fontsize=7.6,
        fontweight="bold",
        family="monospace",
        color="#F0402A" if t == 10 else "#05080f",
        pad=3,
    )
    ax.set_xlabel(
        f"B:{f(p['base'])} I4:{f(p['int4'])} Q8:{f(p['qp8'])} S:{f(p['sgd'])}",
        fontsize=6.9,
        fontweight="bold",
        family="monospace",
        color="#059669" if (p["qp8"] == t and p["base"] != t) else "#1e293b",
        labelpad=2,
    )

fig.text(0.015, 0.968, "ALL 48 HELD-OUT R_test SAMPLES (#01–#48) FOR FIG. 01 SELECTION", fontsize=12.5, fontweight="bold", color="#05080f")
fig.text(
    0.015,
    0.942,
    "Legend below each image: B=Base, I4=Int4+, Q8=Slot 8 CWSR-QP, S=Full SGD (O = Class 10 OOD). Green text = Slot 8 fixed Base error.",
    fontsize=9.0,
    color="#334155",
)
fig.savefig(OUT, dpi=200)
plt.close(fig)
print("Saved:", OUT)
