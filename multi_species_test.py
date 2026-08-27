"""
ทดลอง: เอารูป 4 ชนิดมารวมเป็นรูปเดียว แล้วดูว่าโมเดลทายว่าอะไร

ตอบคำถามว่าโมเดลจะให้ชื่อเดียวหรือ 4 ชื่อ และถ้าอยากได้ 4 ชื่อต้องทำยังไง
ผลลัพธ์: results_multitest/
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

DATA_DIR = "split_dataset_nocrop"
OUT = "results_multitest"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(OUT, exist_ok=True)

classes = [c.strip() for c in open("classes.txt", encoding="utf-8") if c.strip()]
short = [c.replace(" 4X", "") for c in classes]
N = len(classes)

tf = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def build(kind):
    if kind == "EfficientNet-B0":
        m = models.efficientnet_b0(weights=None)
        m.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, N))
        ck = "EfficientNetB0_tif_best.pth"
    elif kind == "DenseNet121":
        m = models.densenet121(weights=None)
        m.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(1024, N))
        ck = "DenseNet121_tif_best.pth"
    else:
        m = models.resnet50(weights=None)
        m.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(2048, N))
        ck = "ResNet50_tif_best.pth"
    m.load_state_dict(torch.load(ck, map_location=DEVICE))
    return m.to(DEVICE).eval()


@torch.no_grad()
def predict(model, pil):
    x = tf(pil.convert("RGB")).unsqueeze(0).to(DEVICE)
    return F.softmax(model(x), dim=1)[0].cpu().numpy()


# ---------- สร้างรูปรวม 2x2 ----------
srcs = []
for c in classes:
    d = os.path.join(DATA_DIR, "test", c)
    f = sorted(os.listdir(d))[0]
    srcs.append((c, f, Image.open(os.path.join(d, f)).convert("RGB")))

w, h = srcs[0][2].size
combo = Image.new("RGB", (w * 2, h * 2), "white")
pos = [(0, 0), (w, 0), (0, h), (w, h)]
for (c, f, im), p in zip(srcs, pos):
    combo.paste(im.resize((w, h)), p)
combo.save(f"{OUT}/combined_4species.png")
print(f"สร้างรูปรวม {combo.size[0]}x{combo.size[1]} -> {OUT}/combined_4species.png")
print(f"เรียง: [ซ้ายบน {short[0]}] [ขวาบน {short[1]}] [ซ้ายล่าง {short[2]}] [ขวาล่าง {short[3]}]\n")

kinds = ["EfficientNet-B0", "DenseNet121", "ResNet50"]
combo_probs, quad_rows = {}, {}

for k in kinds:
    m = build(k)
    p = predict(m, combo)
    combo_probs[k] = p
    quad_rows[k] = [predict(m, im) for _, _, im in srcs]
    del m

# ---------- รายงาน ----------
print("=" * 74)
print("1) ป้อน 'รูปรวม' เข้าไปทั้งใบ — โมเดลตอบได้ชื่อเดียว")
print("=" * 74)
hdr = f"{'โมเดล':<17}" + "".join(f"{s:>14}" for s in short)
print(hdr)
for k in kinds:
    p = combo_probs[k]
    row = "".join(f"{v*100:>13.1f}%" for v in p)
    print(f"{k:<17}{row}   -> {short[int(p.argmax())]}")
print(f"\nผลรวมความน่าจะเป็น = {combo_probs['DenseNet121'].sum():.4f} (softmax บังคับให้เป็น 1 เสมอ)")

print("\n" + "=" * 74)
print("2) ตัดเป็น 4 ส่วนแล้วป้อนทีละส่วน — ได้ครบ 4 ชื่อ")
print("=" * 74)
for k in kinds:
    print(f"\n{k}")
    ok = 0
    for (c, f, _), p in zip(srcs, quad_rows[k]):
        pred = int(p.argmax()); good = classes[pred] == c
        ok += good
        print(f"   จริง {short[classes.index(c)]:<18} ทาย {short[pred]:<18} "
              f"conf {p[pred]*100:5.1f}%  {'ถูก' if good else 'ผิด'}")
    print(f"   -> {ok}/4")

# ---------- รูปสรุป ----------
fig = plt.figure(figsize=(16, 9))
gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1])
gs.update(bottom=0.42)

ax = fig.add_subplot(gs[0, 0])
ax.imshow(combo); ax.axis("off")
ax.set_title("Input: 4 species in ONE image", fontsize=12, fontweight="bold")
for (tx, ty), s in zip([(0.02, 0.97), (0.52, 0.97), (0.02, 0.47), (0.52, 0.47)], short):
    ax.text(tx, ty, s, transform=ax.transAxes, fontsize=9, color="white", va="top",
            bbox=dict(fc="black", alpha=0.65, pad=2, ec="none"))

ax = fig.add_subplot(gs[0, 1:])
x = np.arange(N); bw = 0.26
for i, k in enumerate(kinds):
    ax.bar(x + (i - 1) * bw, combo_probs[k] * 100, bw, label=k)
ax.set_xticks(x); ax.set_xticklabels(short, fontsize=10)
ax.set_ylabel("softmax probability (%)"); ax.set_ylim(0, 105)
ax.set_title("Prediction on the COMBINED image — one label only, probabilities sum to 100%",
             fontsize=11, fontweight="bold")
ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)
for i, k in enumerate(kinds):
    j = int(combo_probs[k].argmax())
    ax.text(j + (i - 1) * bw, combo_probs[k][j] * 100 + 2,
            f"{combo_probs[k][j]*100:.0f}%", ha="center", fontsize=8)

for q in range(4):
    ax = fig.add_axes([0.055 + q * 0.235, 0.04, 0.205, 0.30])
    ax.imshow(srcs[q][2]); ax.axis("off")
    p = quad_rows["DenseNet121"][q]
    pred = int(p.argmax()); good = classes[pred] == srcs[q][0]
    ax.set_title(f"quadrant {q+1}\ntrue: {short[classes.index(srcs[q][0])]}\n"
                 f"pred: {short[pred]} ({p[pred]*100:.0f}%)",
                 fontsize=9, color="green" if good else "red")

fig.suptitle("Feeding 4 species as one image vs. splitting into 4 tiles  (bottom row = DenseNet121)",
             fontsize=13, fontweight="bold")
fig.savefig(f"{OUT}/multi_species_test.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"\nบันทึกรูปสรุป -> {OUT}/multi_species_test.png")
