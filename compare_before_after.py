"""
กราฟเปรียบเทียบโมเดลก่อนปรับจูน (best_model1/) กับหลังปรับจูน (trainmodel/)

ออก 3 ไฟล์ใน results_compare/
  1. learning_curves_before_after.png  line chart - val acc / val loss ต่อ epoch
  2. test_metrics_before_after.png     grouped bar - เมตริกสุดท้าย
  3. accuracy_slope.png                slope chart - accuracy ก่อน -> หลัง
"""

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "results_compare"
os.makedirs(OUT, exist_ok=True)

OLD_ROOT = "../best_model1"
NEW_ROOT = "."
MODELS = [("EfficientNet-B0", "results"),
          ("DenseNet121", "results_densenet"),
          ("ResNet50", "results_resnet")]

# palette: validated with dataviz validator (all PASS, adjacent CVD dE 24.7)
C_BEFORE = "#eb6834"   # categorical slot 2
C_AFTER = "#2a78d6"    # categorical slot 1
SLOT3 = "#1baf7a"
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

plt.rcParams.update({
    "font.family": ["DejaVu Sans"],
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
    "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
})


def load(root, sub, fname):
    p = os.path.join(root, sub, fname)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


hist = {m: {"before": load(OLD_ROOT, s, "history.json"),
            "after": load(NEW_ROOT, s, "history.json")} for m, s in MODELS}
mets = {m: {"before": load(OLD_ROOT, s, "metrics_summary.json"),
            "after": load(NEW_ROOT, s, "metrics_summary.json")} for m, s in MODELS}

# =====================================================================
# 1. LINE CHART - learning curves
# =====================================================================
fig, axes = plt.subplots(2, 3, figsize=(15.5, 8), sharex="col")
for col, (name, _) in enumerate(MODELS):
    for row, key, label in ((0, "val_acc", "validation accuracy"),
                            (1, "val_loss", "validation loss")):
        ax = axes[row][col]
        ax.grid(True, alpha=0.9, zorder=0)
        ax.set_axisbelow(True)
        for when, color in (("before", C_BEFORE), ("after", C_AFTER)):
            h = hist[name][when]
            if not h:
                continue
            y = h[key]
            xs = np.arange(1, len(y) + 1)
            ax.plot(xs, y, lw=2, color=color, zorder=3,
                    label=when + " (" + str(len(y)) + " ep)", solid_capstyle="round")
            bi = int(np.argmax(y)) if key == "val_acc" else int(np.argmin(y))
            ax.plot(bi + 1, y[bi], "o", ms=8, color=color, zorder=4,
                    mec=SURFACE, mew=2)
            ax.annotate(format(y[bi], ".3f"), (bi + 1, y[bi]),
                        textcoords="offset points",
                        xytext=(0, 11 if when == "after" else -16), ha="center",
                        fontsize=9, color=INK2, fontweight="bold",
                        bbox=dict(facecolor=SURFACE, edgecolor="none",
                                  boxstyle="round,pad=0.18", alpha=0.88))
        if row == 0:
            ax.set_title(name, fontsize=13, fontweight="bold", pad=10)
            ax.set_ylim(0.15, 1.08)
        else:
            ax.set_xlabel("epoch", fontsize=10)
        if col == 0:
            ax.set_ylabel(label, fontsize=10)
        ax.legend(fontsize=9, loc="lower right" if row == 0 else "upper right")

fig.suptitle("Learning curves before vs after tuning  -  validation set, 3 architectures",
             fontsize=15, fontweight="bold", y=0.98)
fig.text(0.5, 0.005,
         "Marker = best epoch (max accuracy / min loss).  Before: LR decayed to 0, so training "
         "stopped while still improving.  After: eta_min keeps LR alive, curves plateau then stop.",
         ha="center", fontsize=9, color=MUTED)
fig.tight_layout(rect=[0, 0.025, 1, 0.96])
fig.savefig(OUT + "/learning_curves_before_after.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("1/3 -> " + OUT + "/learning_curves_before_after.png")

# =====================================================================
# 2. GROUPED BAR - final test metrics
# =====================================================================
KEYS = [("accuracy", "Accuracy"), ("macro_f1", "Macro F1"),
        ("weighted_f1", "Weighted F1"), ("cohen_kappa", "Cohen kappa"),
        ("mcc", "MCC"), ("roc_auc_macro_ovr", "ROC-AUC")]
fig, axes = plt.subplots(1, 3, figsize=(16, 5.4), sharey=True)
xs = np.arange(len(KEYS))
bw = 0.36
handles = None
for ax, (name, _) in zip(axes, MODELS):
    ax.grid(True, axis="y", alpha=0.9, zorder=0)
    ax.set_axisbelow(True)
    vb = [mets[name]["before"].get(k, np.nan) for k, _ in KEYS]
    va = [mets[name]["after"].get(k, np.nan) for k, _ in KEYS]
    ax.bar(xs - 0.5 * bw, vb, bw * 0.94, color=C_BEFORE, zorder=3,
           label="before", linewidth=0)
    ax.bar(xs + 0.5 * bw, va, bw * 0.94, color=C_AFTER, zorder=3,
           label="after", linewidth=0)
    # selective label: one delta per metric pair, not a number on every bar
    for xi, b, a in zip(xs, vb, va):
        d = a - b
        ax.text(xi, max(a, b) + 0.008, format(d, "+.3f"), ha="center",
                fontsize=8.5, va="bottom", fontweight="bold",
                color="#006300" if d > 0 else ("#c62828" if d < 0 else MUTED))
    ax.set_xticks(xs)
    ax.set_xticklabels([lab for _, lab in KEYS], rotation=35, ha="right", fontsize=9)
    ax.set_ylim(0.80, 1.055)
    ax.set_title(name, fontsize=13, fontweight="bold", pad=10)
    if handles is None:
        handles = ax.get_legend_handles_labels()
axes[0].set_ylabel("score", fontsize=10)
fig.legend(handles[0], handles[1], fontsize=10, loc="upper right",
           bbox_to_anchor=(0.995, 0.965), ncol=2, frameon=False)
fig.suptitle("Test-set metrics before vs after tuning  (n = 40 images)",
             fontsize=15, fontweight="bold")
fig.text(0.5, 0.005,
         "Labels show the change (after - before).  y-axis starts at 0.80 so differences are visible - bars are not zero-based.  Exact values in comparison_table.csv.",
         ha="center", fontsize=9, color=MUTED)
fig.tight_layout(rect=[0, 0.03, 1, 0.95])
fig.savefig(OUT + "/test_metrics_before_after.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("2/3 -> " + OUT + "/test_metrics_before_after.png")

# =====================================================================
# 3. SLOPE CHART - accuracy before -> after
# =====================================================================
fig, ax = plt.subplots(figsize=(10.5, 6.5))
ax.grid(True, axis="y", alpha=0.9, zorder=0)
ax.set_axisbelow(True)
colors = [C_AFTER, C_BEFORE, SLOT3]
befores = [mets[n]["before"]["accuracy"] for n, _ in MODELS]
afters = [mets[n]["after"]["accuracy"] for n, _ in MODELS]


def stack_offsets(vals, gap=0.004, step=15):
    # ties (or near-ties) would overprint -> spread their labels vertically
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    off = [0.0] * len(vals)
    groups, cur = [], [order[0]]
    for i in order[1:]:
        if abs(vals[i] - vals[cur[-1]]) < gap:
            cur.append(i)
        else:
            groups.append(cur); cur = [i]
    groups.append(cur)
    for g in groups:
        if len(g) == 1:
            continue
        span = (len(g) - 1) * step
        for j, i in enumerate(g):
            off[i] = span / 2 - j * step
    return off


off_b = stack_offsets(befores)
off_a = stack_offsets(afters)

for idx, ((name, _), c) in enumerate(zip(MODELS, colors)):
    b, a = befores[idx], afters[idx]
    ax.plot([0, 1], [b, a], lw=2, color=c, marker="o", ms=9,
            mec=SURFACE, mew=2, zorder=3, label=name, solid_capstyle="round")
    ax.annotate(format(b * 100, ".1f") + "%", (0, b), textcoords="offset points",
                xytext=(-12, off_b[idx]), ha="right", va="center", fontsize=11,
                fontweight="bold", color=INK)
    ax.annotate(name + "   " + format(a * 100, ".1f") + "%", (1, a),
                textcoords="offset points", xytext=(14, off_a[idx]), ha="left",
                va="center", fontsize=11, fontweight="bold", color=INK)
ax.set_xlim(-0.45, 1.02)
ax.set_xticks([0, 1])
ax.set_xticklabels(["before", "after"], fontsize=12, fontweight="bold")
ax.tick_params(axis="x", colors=INK)
ax.set_ylim(0.855, 1.02)
ticks = [0.86, 0.90, 0.94, 0.98, 1.00]
ax.set_yticks(ticks)
ax.set_yticklabels([format(v * 100, ".0f") + "%" for v in ticks])
ax.set_ylabel("test accuracy", fontsize=11)
ax.legend(fontsize=10, loc="upper left", ncol=1)
ax.spines["bottom"].set_visible(False)
ax.set_title("Test accuracy: before vs after tuning", fontsize=15,
             fontweight="bold", pad=14)
fig.text(0.5, 0.01,
         "All three trained on the same uncropped data with the same config "
         "(except UNFREEZE_LAST_N).  n = 40 test images.",
         ha="center", fontsize=9, color=MUTED)
fig.tight_layout(rect=[0, 0.035, 1, 1])
fig.savefig(OUT + "/accuracy_slope.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("3/3 -> " + OUT + "/accuracy_slope.png")

# ---- table view (accessibility relief + thesis copy-paste) ----
lines = ["model,metric,before,after,delta"]
print()
print("model             metric            before    after    delta")
for name, _ in MODELS:
    for k, lab in KEYS:
        b = mets[name]["before"].get(k, float("nan"))
        a = mets[name]["after"].get(k, float("nan"))
        tag = name if k == "accuracy" else ""
        print(tag.ljust(18) + lab.ljust(16)
              + format(b, ".4f").rjust(8) + format(a, ".4f").rjust(9)
              + format(a - b, "+.4f").rjust(9))
        lines.append(name + "," + lab + "," + format(b, ".4f") + ","
                     + format(a, ".4f") + "," + format(a - b, "+.4f"))
    print()
open(OUT + "/comparison_table.csv", "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("table -> " + OUT + "/comparison_table.csv")
