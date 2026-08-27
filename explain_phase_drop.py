"""รูปอธิบายว่าทำไม val loss ของรอบใหม่ถึงดิ่งเป็นหน้าผาที่ epoch 11"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C_BEFORE = "#eb6834"
C_AFTER = "#2a78d6"
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

plt.rcParams.update({
    "font.family": ["DejaVu Sans"],
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
    "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
})

MODELS = [("EfficientNet-B0", "results"), ("DenseNet121", "results_densenet"),
          ("ResNet50", "results_resnet")]
NMAX = 26

fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), sharey=True)
for ax, (name, rd) in zip(axes, MODELS):
    hb = json.load(open("../best_model1/" + rd + "/history.json", encoding="utf-8"))
    ha = json.load(open(rd + "/history.json", encoding="utf-8"))
    ax.grid(True, alpha=0.9, zorder=0)
    ax.set_axisbelow(True)

    # แถบพื้นหลังแยกสองเฟส
    ax.axvspan(0.5, 10.5, color="#f0efec", alpha=0.7, zorder=1, lw=0)
    ax.axvline(10.5, color=AXIS, lw=1.5, zorder=2)

    for h, c, lab in ((hb, C_BEFORE, "before"), (ha, C_AFTER, "after")):
        y = h["val_loss"][:NMAX]
        ax.plot(np.arange(1, len(y) + 1), y, lw=2, color=c, zorder=3,
                label=lab, solid_capstyle="round")

    # ชี้หน้าผา
    y11 = ha["val_loss"][10]
    y13 = ha["val_loss"][12]
    ax.annotate("", xy=(13, y13), xytext=(11, ha["val_loss"][9]),
                arrowprops=dict(arrowstyle="-|>", color=C_AFTER, lw=2,
                                connectionstyle="arc3,rad=-0.25"), zorder=4)
    drop = ha["val_loss"][9] - y13
    ax.annotate("-" + format(drop, ".2f") + " in 3 epochs",
                xy=(14.2, (ha["val_loss"][9] + y13) / 2), fontsize=10,
                color=C_AFTER, fontweight="bold", va="center",
                bbox=dict(facecolor=SURFACE, edgecolor="none",
                          boxstyle="round,pad=0.25", alpha=0.9), zorder=5)

    ax.set_title(name, fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("epoch", fontsize=10)
    ax.set_xlim(0.5, NMAX)
    ax.legend(fontsize=10, loc="lower left")

axes[0].set_ylabel("validation loss", fontsize=10)
axes[0].text(5.5, 1.42, "PHASE 1\nhead only", ha="center", va="top",
             fontsize=10, color=INK2, fontweight="bold")
axes[0].text(18, 1.42, "PHASE 2\nbackbone unfrozen", ha="center", va="top",
             fontsize=10, color=INK2, fontweight="bold")

fig.suptitle("Why the new runs fall off a cliff at epoch 11 - the phase-2 boundary",
             fontsize=15, fontweight="bold")
fig.text(0.5, 0.005,
         "Both runs unfreeze the backbone at epoch 11. The difference is the backbone learning rate: "
         "1e-5 before (barely moves) vs 1e-4 after (adapts immediately).",
         ha="center", fontsize=9.5, color=MUTED)
fig.tight_layout(rect=[0, 0.035, 1, 0.94])
fig.savefig("results_compare/phase2_cliff_explained.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("-> results_compare/phase2_cliff_explained.png")
