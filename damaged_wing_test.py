"""
ทดสอบความทนทาน: ปีกแหว่ง/ขาด แล้วโมเดลยังทายถูกไหม

ไม่มีภาพปีกเสียหายจริงในชุดข้อมูล จึงจำลองขึ้นมาโดย
  1. หาบริเวณปีกจากความสว่าง (ปีกเข้มกว่าพื้นหลัง)
  2. กัดแหว่งจาก "ขอบปีก" ด้วยวงกลมสีพื้นหลัง + noise ให้เนียน
  3. ไล่ระดับ 0 / 10 / 20 / 30 / 40 / 50 % ของพื้นที่ปีก

วัดบน test set 40 ภาพ ทั้ง 3 โมเดล (หลังปรับจูน)
ผลลัพธ์: results_damage/
"""

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

Image.MAX_IMAGE_PIXELS = None
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT = "results_damage"
os.makedirs(OUT, exist_ok=True)
SEED = 42

classes = [c.strip() for c in open("classes.txt", encoding="utf-8") if c.strip()]
short = [c.replace(" 4X", "") for c in classes]
N = len(classes)
LEVELS = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50]

SER = ["#2a78d6", "#eb6834", "#1baf7a"]
SURFACE = "#fcfcfb"; INK = "#0b0b0b"; INK2 = "#52514e"; MUTED = "#898781"
GRID = "#e1e0d9"; AXIS = "#c3c2b7"; OKC = "#0a7b4a"; BADC = "#b3261e"; WARNC = "#a86400"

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
    "EfficientNet-B0": ("EfficientNetB0_tif_best.pth", 1280),
    "DenseNet121": ("DenseNet121_tif_best.pth", 1024),
    "ResNet50": ("ResNet50_tif_best.pth", 2048),
}


def build(kind):
    ck, nf = SPECS[kind]
    if kind == "EfficientNet-B0":
        m = models.efficientnet_b0(weights=None)
        m.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(nf, N))
    elif kind == "DenseNet121":
        m = models.densenet121(weights=None)
        m.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(nf, N))
    else:
        m = models.resnet50(weights=None)
        m.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(nf, N))
    m.load_state_dict(torch.load(ck, map_location=DEV))
    return m.to(DEV).eval()


# ---------------------------------------------------------------- จำลองปีกแหว่ง
def wing_mask(arr):
    """คืน mask ของบริเวณปีก + สีพื้นหลังแยกรายช่องสี (พื้นหลังเป็นเขียวอมฟ้า ไม่ใช่เทา)"""
    gray = arr.mean(axis=2)
    h, w = gray.shape
    sl = [(slice(0, h // 8), slice(0, w // 8)), (slice(0, h // 8), slice(-w // 8, None)),
          (slice(-h // 8, None), slice(0, w // 8)), (slice(-h // 8, None), slice(-w // 8, None))]
    corner_px = np.concatenate([arr[a, b].reshape(-1, 3) for a, b in sl])   # (n,3)
    bg_rgb = np.median(corner_px, axis=0)                                    # (3,)
    bg_std = corner_px.std(axis=0)                                           # (3,)
    return gray < (bg_rgb.mean() - 9), bg_rgb, bg_std


def bite(arr, frac, rng):
    """กัดแหว่งจากขอบปีกให้หายไปประมาณ frac ของพื้นที่ปีก"""
    if frac <= 0:
        return arr.copy(), 0.0
    mask, bg_rgb, bg_std = wing_mask(arr)
    total = mask.sum()
    if total < 50:
        return arr.copy(), 0.0
    h, w = mask.shape
    yy, xx = np.mgrid[0:h, 0:w]

    # จุดขอบปีก = พิกเซลปีกที่มีเพื่อนบ้านเป็นพื้นหลัง
    pad = np.pad(mask, 1)
    nb = (pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:])
    edge = mask & ~nb
    ey, ex = np.nonzero(edge)
    if len(ey) == 0:
        ey, ex = np.nonzero(mask)

    out = arr.astype(np.float32).copy()
    removed = np.zeros_like(mask)
    target = frac * total
    tries = 0
    # กัดทีละคำจนกว่าจะครบสัดส่วน (คำละไม่เกิน ~18% ของปีก ให้ดูเป็นรอยแหว่งหลายรอย)
    # นับเฉพาะพิกเซล "ปีก" ที่หายไป ไม่นับพื้นหลังที่วงกลมทับ
    while (removed & mask).sum() < target and tries < 400:
        tries += 1
        i = rng.integers(len(ey))
        cy, cx = ey[i], ex[i]
        remain = target - (removed & mask).sum()
        r = float(np.sqrt(max(remain, 1) / np.pi))
        r = min(r, np.sqrt(0.18 * total / np.pi))
        r = max(r, 3.0)
        disk = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
        new = disk & mask & ~removed
        if new.sum() == 0:
            continue
        removed |= disk
        n_px = int(disk.sum())
        fill = rng.normal(bg_rgb, np.maximum(bg_std, 1.5), size=(n_px, 3))
        out[disk] = np.clip(fill, 0, 255)
    got = (removed & mask).sum() / total
    return np.clip(out, 0, 255).astype(np.uint8), float(got)


@torch.no_grad()
def predict(m, pil):
    p = F.softmax(m(tf(pil).unsqueeze(0).to(DEV)), 1)[0].cpu().numpy()
    return int(p.argmax()), float(p.max())


# ---------------------------------------------------------------- เตรียมภาพ
items = []
for ci, c in enumerate(classes):
    d = os.path.join("split_dataset_nocrop/test", c)
    for f in sorted(os.listdir(d)):
        items.append((ci, os.path.join(d, f)))
print(f"test {len(items)} ภาพ · ระดับความเสียหาย {[int(l*100) for l in LEVELS]} %\n")

rng = np.random.default_rng(SEED)
damaged = {}   # (idx, level) -> PIL
actual = {lv: [] for lv in LEVELS}
for idx, (ci, path) in enumerate(items):
    arr = np.asarray(Image.open(path).convert("RGB"))
    for lv in LEVELS:
        d, got = bite(arr, lv, np.random.default_rng(SEED + idx * 17 + int(lv * 100)))
        damaged[(idx, lv)] = Image.fromarray(d)
        actual[lv].append(got)

print("ตรวจว่ากัดได้ตามเป้าจริงไหม")
for lv in LEVELS:
    print(f"   ตั้งเป้า {lv*100:>4.0f}%   ได้จริงเฉลี่ย {np.mean(actual[lv])*100:>5.1f}%")

# ---------------------------------------------------------------- วัดผล
res = {}
print(f"\n{'โมเดล':<18}" + "".join(f"{int(l*100):>7}%" for l in LEVELS))
for kind in SPECS:
    m = build(kind)
    accs, confs = [], []
    for lv in LEVELS:
        ok, cs = 0, []
        for idx, (ci, _) in enumerate(items):
            pi, cf = predict(m, damaged[(idx, lv)])
            ok += (pi == ci); cs.append(cf)
        accs.append(ok / len(items)); confs.append(float(np.mean(cs)))
    res[kind] = (accs, confs)
    print(f"{kind:<18}" + "".join(f"{a*100:>7.1f}" for a in accs))
    del m

print(f"\n{'ความมั่นใจเฉลี่ย':<18}" + "".join(f"{int(l*100):>7}%" for l in LEVELS))
for kind in SPECS:
    print(f"{kind:<18}" + "".join(f"{c*100:>7.1f}" for c in res[kind][1]))

# ---------------------------------------------------------------- รูป 1: ตัวอย่างภาพ
mdl = build("DenseNet121")
fig, axes = plt.subplots(2, len(LEVELS), figsize=(3.0 * len(LEVELS), 6.6))
picks = [0, 10]   # guttifer ใบแรก, mahasarakhamense ใบแรก
for r, pidx in enumerate(picks):
    ci = items[pidx][0]
    for c, lv in enumerate(LEVELS):
        ax = axes[r][c]
        im = damaged[(pidx, lv)]
        ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#d8d7d1")
        pi, cf = predict(mdl, im)
        good = pi == ci
        ax.set_xlabel(f"{short[pi]}\n{cf*100:.0f}%  " + ("ถูก" if good else "ผิด"),
                      fontsize=9.5, color=OKC if good else BADC, fontweight="bold", labelpad=6)
        if r == 0:
            ax.set_title(("ต้นฉบับ" if lv == 0 else f"แหว่ง {int(lv*100)}%"),
                         fontsize=12, fontweight="bold", pad=8,
                         color=INK if lv == 0 else (WARNC if lv <= 0.3 else BADC))
    axes[r][0].set_ylabel(short[ci], fontsize=11, fontweight="bold", labelpad=8)
fig.suptitle("ตัวอย่างปีกที่จำลองความเสียหาย และผลทำนายของ DenseNet121",
             fontsize=14, fontweight="bold", y=0.995)
fig.text(0.5, 0.012, "กัดแหว่งจากขอบปีกด้วยสีพื้นหลัง + noise · เปอร์เซ็นต์คือสัดส่วนพื้นที่ปีกที่หายไป",
         ha="center", fontsize=9.5, color=MUTED)
fig.tight_layout(rect=[0, 0.03, 1, 0.955])
fig.savefig(OUT + "/damaged_examples.png", dpi=150, bbox_inches="tight")
plt.close(fig)
del mdl
print("\n-> " + OUT + "/damaged_examples.png")

# ---------------------------------------------------------------- รูป 2: กราฟเส้น
fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
xs = [l * 100 for l in LEVELS]
for j, (key, ylab, ttl) in enumerate([(0, "accuracy (%)", "ความแม่นยำ"),
                                      (1, "ความมั่นใจเฉลี่ย (%)", "ความมั่นใจ")]):
    ax = axes[j]
    ax.grid(True, alpha=0.9, zorder=0); ax.set_axisbelow(True)
    for k, kind in enumerate(SPECS):
        ys = [v * 100 for v in res[kind][key]]
        ax.plot(xs, ys, lw=2, marker="o", ms=8, color=SER[k], zorder=3,
                mec=SURFACE, mew=1.6, label=kind, solid_capstyle="round")
        ax.annotate(f"{ys[-1]:.0f}%", (xs[-1], ys[-1]), textcoords="offset points",
                    xytext=(9, 0), fontsize=10, fontweight="bold", color=SER[k], va="center")
    if j == 0:
        ax.axhline(25, ls="--", lw=1.2, c=MUTED, zorder=2)
        ax.text(1, 26.5, "เดาสุ่ม 25%", fontsize=9.5, color=MUTED)
    ax.set_xlabel("พื้นที่ปีกที่หายไป (%)", fontsize=11)
    ax.set_ylabel(ylab, fontsize=11)
    ax.set_title(ttl, fontsize=13, fontweight="bold", pad=10)
    ax.set_xticks(xs); ax.set_ylim(0, 105)
    ax.legend(fontsize=10, loc="lower left")
fig.suptitle("ปีกแหว่งมากขึ้น โมเดลยังไหวไหม — test set 40 ภาพทุกจุด",
             fontsize=15, fontweight="bold")
fig.tight_layout(rect=[0, 0.01, 1, 0.93])
fig.savefig(OUT + "/damage_curve.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("-> " + OUT + "/damage_curve.png")

# ---------------------------------------------------------------- ตาราง csv
with open(OUT + "/damage_results.csv", "w", encoding="utf-8") as f:
    f.write("model,damage_pct,accuracy,mean_confidence\n")
    for kind in SPECS:
        for i, lv in enumerate(LEVELS):
            f.write(f"{kind},{int(lv*100)},{res[kind][0][i]:.4f},{res[kind][1][i]:.4f}\n")
print("-> " + OUT + "/damage_results.csv")
