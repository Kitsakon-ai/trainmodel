"""
ภาพเปรียบเทียบ: โมเดลที่เทรนด้วยภาพ crop เจอ "ภาพเต็ม" แล้วเป็นยังไง

ใช้โมเดลจาก ../best_model (เทรนด้วยภาพ crop) ทำนายภาพเดียวกัน 2 แบบ
  - ภาพเต็ม  จาก split_dataset_nocrop/test   (แบบที่แอปรับอัปโหลดจริง)
  - ภาพ crop จาก split_dataset/test          (แบบที่โมเดลถูกเทรนมา)

ผลลัพธ์: results_compare/crop_vs_full_visual.png
"""

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

Image.MAX_IMAGE_PIXELS = None
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CROP_MODEL_DIR = "../best_model"
OUT = "results_compare"
os.makedirs(OUT, exist_ok=True)

classes = [c.strip() for c in open("classes.txt", encoding="utf-8") if c.strip()]
short = [c.replace(" 4X", "") for c in classes]
N = len(classes)

# palette เดียวกับกราฟอื่นในรายงาน
SURFACE = "#fcfcfb"; INK = "#0b0b0b"; INK2 = "#52514e"; MUTED = "#898781"
OKC = "#0a7b4a"; BADC = "#b3261e"
plt.rcParams.update({
    "font.family": ["Leelawadee UI", "Tahoma", "DejaVu Sans"],
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK,
})

tf = transforms.Compose([
    transforms.Resize((256, 256)), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

SPECS = {
    "EfficientNet-B0": ("EfficientNetB0_tif_best.pth", 1280),
    "DenseNet121": ("DenseNet121_tif_best.pth", 1024),
    "ResNet50": ("ResNet50_tif_best.pth", 2048),
}


def build(kind):
    ck, nf = SPECS[kind]
    if kind == "EfficientNet-B0":
        m = models.efficientnet_b0(weights=None)
        m.classifier = nn.Sequential(nn.Dropout(0.4), nn.Linear(nf, N))
    elif kind == "DenseNet121":
        m = models.densenet121(weights=None)
        m.classifier = nn.Sequential(nn.Dropout(0.4), nn.Linear(nf, N))
    else:
        m = models.resnet50(weights=None)
        m.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(nf, N))
    m.load_state_dict(torch.load(os.path.join(CROP_MODEL_DIR, ck), map_location=DEV))
    return m.to(DEV).eval()


@torch.no_grad()
def acc_on(model, root):
    ds = datasets.ImageFolder(root, transform=tf)
    dl = DataLoader(ds, batch_size=32, shuffle=False)
    ok = tot = 0
    for x, y in dl:
        ok += (model(x.to(DEV)).argmax(1).cpu() == y).sum().item()
        tot += len(y)
    return ok / tot


@torch.no_grad()
def predict(model, pil):
    p = F.softmax(model(tf(pil.convert("RGB")).unsqueeze(0).to(DEV)), 1)[0].cpu().numpy()
    return int(p.argmax()), float(p.max())


# ---------- ยืนยันตัวเลขก่อน ----------
print("ตรวจว่า ../best_model คือโมเดลที่เทรนด้วยภาพ crop จริง\n")
print(f"{'โมเดล':<18}{'test ภาพ crop':>16}{'test ภาพเต็ม':>16}{'ตกลง':>10}")
accs = {}
mdls = {}
for k in SPECS:
    m = build(k)
    mdls[k] = m
    a_crop = acc_on(m, "split_dataset/test")
    a_full = acc_on(m, "split_dataset_nocrop/test")
    accs[k] = (a_crop, a_full)
    print(f"{k:<18}{a_crop*100:>15.1f}%{a_full*100:>15.1f}%{(a_crop-a_full)*100:>9.1f}")

# ---------- เลือกตัวอย่าง 1 ใบต่อชนิด ----------
pairs = []
for ci, c in enumerate(classes):
    fd = os.path.join("split_dataset_nocrop/test", c)
    cd = os.path.join("split_dataset/test", c)
    stem = sorted(os.path.splitext(f)[0] for f in os.listdir(fd))[0]
    full = Image.open(os.path.join(fd, stem + ".tif")).convert("RGB")
    crop = Image.open(os.path.join(cd, stem + ".png")).convert("RGB")
    pairs.append((ci, c, stem, full, crop))

# ---------- รูป ----------
MODEL = "EfficientNet-B0"
m = mdls[MODEL]
rows = len(pairs)
fig, axes = plt.subplots(rows, 2, figsize=(9.6, 2.95 * rows))

for r, (ci, c, stem, full, crop) in enumerate(pairs):
    for col, (im, tag) in enumerate(((full, "ภาพเต็ม"), (crop, "ภาพ crop"))):
        ax = axes[r][col]
        ax.imshow(im)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor("#d8d7d1"); s.set_linewidth(1)
        pi, conf = predict(m, im)
        good = pi == ci
        col_txt = OKC if good else BADC
        ax.set_xlabel(("ทาย " + short[pi] + "  " + format(conf * 100, ".0f") + "%"
                       + ("   ถูก" if good else "   ผิด")),
                      fontsize=10.5, color=col_txt, fontweight="bold", labelpad=7)
        if r == 0:
            ax.set_title(("ภาพเต็ม — แบบที่แอปรับอัปโหลด" if col == 0
                          else "ภาพ crop — แบบที่โมเดลถูกเทรนมา"),
                         fontsize=12, fontweight="bold", pad=12,
                         color=BADC if col == 0 else OKC)
    axes[r][0].set_ylabel(short[ci], fontsize=11.5, fontweight="bold", labelpad=10)

ca, fa = accs[MODEL]
fig.suptitle("โมเดลที่เทรนด้วยภาพ crop เจอภาพเต็มแล้วพัง — " + MODEL,
             fontsize=14, fontweight="bold", y=1.002)
fig.text(0.5, 0.9655,
         "ตัวอย่างเดียวกันทุกคู่ ต่างแค่ crop หรือไม่ crop   ·   "
         "ทั้งชุด test 40 ภาพ: ภาพ crop " + format(ca * 100, ".1f") + "%  แต่ภาพเต็มเหลือ "
         + format(fa * 100, ".1f") + "%",
         ha="center", fontsize=10.5, color=INK2)
fig.tight_layout(rect=[0, 0.012, 1, 0.9535])
fig.savefig(OUT + "/crop_vs_full_visual.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("\n-> " + OUT + "/crop_vs_full_visual.png")
