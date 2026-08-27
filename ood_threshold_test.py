"""
ทดสอบว่าเกณฑ์ความมั่นใจ 50% ใช้คัด out-of-distribution ได้จริงไหม

ไม่มีรูปแมลงชนิดอื่นในเครื่อง จึงใช้ proxy OOD ที่สร้างจากข้อมูลเดิม:
  - background : ครอปมุมภาพที่ไม่มีปีก  (ควรถูกปฏิเสธแน่ ๆ)
  - scrambled  : สับ patch ปีก 4x4      (สี/พื้นผิวเหมือนเดิม แต่รูปทรงพัง)
  - noise      : สัญญาณรบกวนล้วน
  - combined   : รูป 4 ชนิดรวมกัน
ผลลัพธ์: results_ood/
"""

import os
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Leelawadee UI", "Tahoma", "DejaVu Sans"]

Image.MAX_IMAGE_PIXELS = None
rng = np.random.default_rng(42)
DATA_DIR, OUT = "split_dataset_nocrop", "results_ood"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(OUT, exist_ok=True)

classes = [c.strip() for c in open("classes.txt", encoding="utf-8") if c.strip()]
short = [c.replace(" 4X", "") for c in classes]
N = len(classes)
tf = transforms.Compose([
    transforms.Resize((256, 256)), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

SPECS = {"EfficientNet-B0": ("EfficientNetB0_tif_best.pth", 1280),
         "DenseNet121":     ("DenseNet121_tif_best.pth", 1024),
         "ResNet50":        ("ResNet50_tif_best.pth", 2048)}

def build(kind):
    ck, nf = SPECS[kind]
    if kind == "EfficientNet-B0":
        m = models.efficientnet_b0(weights=None); m.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(nf, N))
    elif kind == "DenseNet121":
        m = models.densenet121(weights=None); m.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(nf, N))
    else:
        m = models.resnet50(weights=None); m.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(nf, N))
    m.load_state_dict(torch.load(ck, map_location=DEV))
    return m.to(DEV).eval()

@torch.no_grad()
def probs(model, pils, bs=16):
    out = []
    for i in range(0, len(pils), bs):
        x = torch.stack([tf(p.convert("RGB")) for p in pils[i:i+bs]]).to(DEV)
        out.append(F.softmax(model(x), dim=1).cpu().numpy())
    return np.concatenate(out)

# ---------------- สร้างชุดทดสอบ ----------------
indist = []
for c in classes:
    d = os.path.join(DATA_DIR, "test", c)
    for f in sorted(os.listdir(d)):
        indist.append(Image.open(os.path.join(d, f)).convert("RGB"))

bg, scram = [], []
for im in indist[::4]:                       # 10 ใบ
    w, h = im.size
    bg.append(im.crop((0, 0, w // 4, h // 4)).resize((w, h)))          # มุมบนซ้าย = พื้นหลัง
    a = np.array(im); ph, pw = h // 4, w // 4
    tiles = [a[r*ph:(r+1)*ph, c2*pw:(c2+1)*pw] for r in range(4) for c2 in range(4)]
    order = rng.permutation(16)
    grid = np.vstack([np.hstack([tiles[order[r*4+c2]] for c2 in range(4)]) for r in range(4)])
    scram.append(Image.fromarray(grid))

noise = [Image.fromarray(rng.integers(0, 255, (368, 491, 3), dtype=np.uint8)) for _ in range(10)]
combined = [Image.open("results_multitest/combined_4species.png").convert("RGB")]

SETS = {"in-distribution (test 40 รูป)": indist, "background (ไม่มีปีก)": bg,
        "scrambled wing": scram, "pure noise": noise, "combined 4 species": combined}

# ---------------- วัดผล ----------------
res = {k: {} for k in SPECS}
for kind in SPECS:
    m = build(kind)
    for name, imgs in SETS.items():
        res[kind][name] = probs(m, imgs)
    del m

THRS = [0.50, 0.70, 0.85]


def rej(kind, name, t):
    return float((res[kind][name].max(axis=1) < t).mean())


print("=" * 104)
print("การกระจายของความมั่นใจสูงสุด")
print("=" * 104)
print(f"{'ชุดข้อมูล':<30}{'โมเดล':<17}{'mean':>8}{'median':>8}{'min':>7}{'max':>7}")
for name in SETS:
    for kind in SPECS:
        mx = res[kind][name].max(axis=1)
        print(f"{name if kind=='EfficientNet-B0' else '':<30}{kind:<17}"
              f"{mx.mean()*100:>7.1f}%{np.median(mx)*100:>7.1f}%"
              f"{mx.min()*100:>6.1f}%{mx.max()*100:>6.1f}%")
    print()

print("=" * 104)
print("อัตราการปฏิเสธที่แต่ละเกณฑ์ (%)  — ยิ่งสูงยิ่งดีทุกแถว ยกเว้น in-distribution ที่ยิ่งต่ำยิ่งดี")
print("=" * 104)
hdr = f"{'ชุดข้อมูล':<30}{'โมเดล':<17}"
for t in THRS:
    hdr += f"{int(t*100):>9}%"
print(hdr)
for name in SETS:
    for kind in SPECS:
        line = f"{name if kind=='EfficientNet-B0' else '':<30}{kind:<17}"
        for t in THRS:
            line += f"{rej(kind, name, t)*100:>9.0f}"
        print(line)
    print()

IND = "in-distribution (test 40 รูป)"
BAD = [k for k in SETS if k != IND]
print("=" * 104)
print("สรุปเชิงตัดสินใจ")
print("=" * 104)
print(f"{'โมเดล':<17}{'เกณฑ์':>7}{'ทิ้งภาพจริงผิด':>19}{'จับ background':>18}{'จับ OOD รวม':>16}")
for kind in SPECS:
    for t in THRS:
        fr = rej(kind, IND, t)
        bg = rej(kind, "background (ไม่มีปีก)", t)
        alln = np.concatenate([res[kind][k].max(axis=1) for k in BAD])
        allr = float((alln < t).mean())
        print(f"{kind if t==THRS[0] else '':<17}{int(t*100):>6}%"
              f"{fr*100:>18.1f}%{bg*100:>17.0f}%{allr*100:>15.0f}%")
    print()

print("=" * 104)
print("สัญญาณทางเลือก: 3 โมเดลเห็นตรงกันไหม")
print("=" * 104)
print(f"{'ชุดข้อมูล':<32}{'ตรงกันทั้ง 3':>14}{'ตรงกัน 2':>12}{'แตกกันหมด':>12}")
for name in SETS:
    preds = np.stack([res[k][name].argmax(1) for k in SPECS])
    agree3 = (preds[0] == preds[1]) & (preds[1] == preds[2])
    uniq = np.array([len(set(preds[:, i])) for i in range(preds.shape[1])])
    print(f"{name:<32}{agree3.mean()*100:>13.0f}%"
          f"{(uniq==2).mean()*100:>11.0f}%{(uniq==3).mean()*100:>11.0f}%")

with open(f"{OUT}/ood_thresholds.csv", "w", encoding="utf-8") as f:
    f.write("model,dataset,mean_conf," + ",".join(f"reject_at_{int(t*100)}" for t in THRS) + "\n")
    for kind in SPECS:
        for name in SETS:
            mx = res[kind][name].max(axis=1)
            f.write(f"{kind},{name},{mx.mean():.4f}," +
                    ",".join(f"{rej(kind,name,t):.4f}" for t in THRS) + "\n")

fig, axes = plt.subplots(1, 3, figsize=(17, 4.9), sharey=True)
bins = np.linspace(0.25, 1.0, 26)
colors = {"in-distribution (test 40 รูป)": "#2e7d32", "background (ไม่มีปีก)": "#c62828",
          "scrambled wing": "#ef6c00", "pure noise": "#6a1b9a", "combined 4 species": "#1565c0"}
labels = {"in-distribution (test 40 รูป)": "in-distribution", "background (ไม่มีปีก)": "background",
          "scrambled wing": "scrambled", "pure noise": "noise", "combined 4 species": "combined"}
LS = {0.50: (":", "#898781"), 0.70: ("--", "#a86400"), 0.85: ("-", "#0a7b4a")}
for ax, kind in zip(axes, SPECS):
    for name in SETS:
        ax.hist(res[kind][name].max(axis=1), bins=bins, alpha=0.55,
                label=labels[name], color=colors[name])
    top = ax.get_ylim()[1]
    for t in THRS:
        st, c = LS[t]
        ax.axvline(t, ls=st, c=c, lw=1.8, zorder=5)
        ax.text(t, top * 0.995, f" {int(t*100)}%", fontsize=9.5, va="top",
                color=c, fontweight="bold")
    ax.set_title(kind, fontweight="bold")
    ax.set_xlabel("max softmax confidence")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("count")
axes[0].legend(fontsize=8, loc="upper left")
fig.suptitle("เกณฑ์ความมั่นใจไหนคัด out-of-distribution ได้จริง — เทียบ 50% / 70% / 85%",
             fontsize=13, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(f"{OUT}/ood_confidence.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("saved -> " + OUT + "/ood_confidence.png")
print("saved -> " + OUT + "/ood_thresholds.csv")
