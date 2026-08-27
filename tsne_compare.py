"""
เทียบ t-SNE ของ feature ก่อนชั้น classifier — 3 โมเดล x ก่อน/หลังปรับจูน

before = ../best_model1  (ก่อนปรับจูน)
after  = .               (หลังปรับจูน)
ใช้ test set เดียวกัน 40 ภาพ (split_dataset_nocrop/test) ทั้งหมด จึงเทียบตรงได้

พร้อม silhouette score บน feature ดิบ — เปลี่ยน "ดูแยกกันชัดขึ้น" ให้เป็นตัวเลข
ผลลัพธ์: results_compare/tsne_before_after.png
"""

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT = "results_compare"
os.makedirs(OUT, exist_ok=True)
SEED = 42

classes = [c.strip() for c in open("classes.txt", encoding="utf-8") if c.strip()]
short = [c.replace(" 4X", "") for c in classes]
N = len(classes)

# 4 สีผ่าน validator แบบ all-pairs (CVD dE 9.2, normal 16.3) + marker ต่างกันเป็น secondary encoding
SER = ["#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"]
MARK = ["o", "s", "^", "D"]
SURFACE = "#fcfcfb"; INK = "#0b0b0b"; INK2 = "#52514e"; MUTED = "#898781"
GRID = "#e1e0d9"; AXIS = "#c3c2b7"
OKC = "#0a7b4a"

plt.rcParams.update({
    "font.family": ["Leelawadee UI", "Tahoma", "DejaVu Sans"],
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
    "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
})

tf = transforms.Compose([
    transforms.Resize((256, 256)), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

SPECS = {
    "EfficientNet-B0": ("EfficientNetB0_tif_best.pth", "results", 1280),
    "DenseNet121": ("DenseNet121_tif_best.pth", "results_densenet", 1024),
    "ResNet50": ("ResNet50_tif_best.pth", "results_resnet", 2048),
}
ROOTS = {"before": "../best_model1", "after": "."}


def build(kind, root):
    ck, _, nf = SPECS[kind]
    if kind == "EfficientNet-B0":
        m = models.efficientnet_b0(weights=None)
        m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(nf, N))
    elif kind == "DenseNet121":
        m = models.densenet121(weights=None)
        m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(nf, N))
    else:
        m = models.resnet50(weights=None)
        m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(nf, N))
    m.load_state_dict(torch.load(os.path.join(root, ck), map_location=DEV))
    return m.to(DEV).eval()


@torch.no_grad()
def features(kind, m, loader):
    """ดึง feature ชั้นก่อน classifier — วิธีต่างกันตามสถาปัตยกรรม"""
    fs, ls = [], []
    for x, y in loader:
        x = x.to(DEV)
        if kind == "EfficientNet-B0":
            f = torch.flatten(m.avgpool(m.features(x)), 1)
        elif kind == "DenseNet121":
            f = torch.flatten(F.adaptive_avg_pool2d(F.relu(m.features(x)), (1, 1)), 1)
        else:
            body = nn.Sequential(*list(m.children())[:-1])
            f = torch.flatten(body(x), 1)
        fs.append(f.cpu().numpy()); ls.append(y.numpy())
    return np.concatenate(fs), np.concatenate(ls)


ds = datasets.ImageFolder("split_dataset_nocrop/test", transform=tf)
dl = DataLoader(ds, batch_size=32, shuffle=False)
n = len(ds)
perp = max(5, min(30, n // 4))
print(f"test {n} ภาพ · perplexity {perp}\n")

res = {}
print(f"{'โมเดล':<18}{'silhouette เดิม':>18}{'silhouette ใหม่':>18}{'เปลี่ยน':>12}")
for kind in SPECS:
    for when, root in ROOTS.items():
        m = build(kind, root)
        X, y = features(kind, m, dl)
        emb = TSNE(n_components=2, perplexity=perp, init="pca",
                   random_state=SEED).fit_transform(X)
        sil = silhouette_score(X, y)
        res[(kind, when)] = (emb, y, sil)
        del m
    sb = res[(kind, "before")][2]; sa = res[(kind, "after")][2]
    print(f"{kind:<18}{sb:>18.4f}{sa:>18.4f}{sa - sb:>+12.4f}")

# ---------------- รูป ----------------
fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.4))
for col, kind in enumerate(SPECS):
    for row, when in enumerate(["before", "after"]):
        ax = axes[row][col]
        emb, y, sil = res[(kind, when)]
        ax.grid(True, alpha=0.9, zorder=0); ax.set_axisbelow(True)
        for ci in range(N):
            mask = y == ci
            ax.scatter(emb[mask, 0], emb[mask, 1], s=52, marker=MARK[ci],
                       c=SER[ci], alpha=0.9, zorder=3, linewidths=1.2,
                       edgecolors=SURFACE, label=short[ci] if (row == 0 and col == 0) else None)
        ax.margins(0.14)
        ax.set_xticklabels([]); ax.set_yticklabels([])
        ax.tick_params(length=0)
        tag = "ก่อนปรับจูน" if when == "before" else "หลังปรับจูน"
        ax.set_title(f"{kind} — {tag}", fontsize=12, fontweight="bold", pad=8)
        ax.text(0.03, 0.965, f"silhouette {sil:.3f}", transform=ax.transAxes,
                fontsize=11, fontweight="bold", va="top",
                color=OKC if when == "after" else INK2,
                bbox=dict(facecolor=SURFACE, edgecolor=AXIS, boxstyle="round,pad=0.32", lw=0.8))
        if col == 0:
            ax.set_ylabel(tag, fontsize=12, fontweight="bold", labelpad=8)

h, l = axes[0][0].get_legend_handles_labels()
fig.legend(h, l, fontsize=11, loc="upper center", bbox_to_anchor=(0.5, 0.945),
           ncol=4, frameon=False, handletextpad=0.35, columnspacing=1.8)

fig.suptitle("t-SNE ของ feature ก่อนชั้น classifier — ทั้ง 3 โมเดล ก่อนและหลังปรับจูน",
             fontsize=15, fontweight="bold", y=0.995)
fig.text(0.5, 0.012,
         "test set เดียวกัน 40 ภาพทุกแผง · silhouette คำนวณจาก feature ดิบ ไม่ใช่จากตำแหน่งใน t-SNE "
         "(ยิ่งเข้าใกล้ 1 ยิ่งแยกกลุ่มขาด) · ระยะห่างระหว่างกลุ่มใน t-SNE ไม่มีความหมายเชิงปริมาณ ดูได้แค่ว่าแยกกลุ่มหรือไม่",
         ha="center", fontsize=9.5, color=MUTED)
fig.tight_layout(rect=[0, 0.028, 1, 0.925])
fig.savefig(OUT + "/tsne_before_after.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("\n-> " + OUT + "/tsne_before_after.png")
