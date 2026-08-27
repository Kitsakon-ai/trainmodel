"""
test_uncropped.py — ทดลอง: เอาโมเดลที่เทรนด้วยภาพ "crop" ไปเทสกับภาพ "ไม่ crop"
==============================================================================
เพื่อวัดผลของ train/test mismatch (domain shift) ว่า accuracy ตกลงเท่าไร
ถ้าลืม crop ตอนใช้งานจริง — พิสูจน์ว่าขั้นตอน crop จำเป็น

เทสด้วย test set ชุดเดิมเป๊ะ (specimen เดียวกัน) 2 เวอร์ชัน:
  - cropped   : split_dataset/test           (.png ที่ crop แล้ว = ตรงกับตอนเทรน)
  - uncropped : dataset_resized/<class>/<stem>.tif  (ภาพเต็มเฟรม ไม่ crop)
"""
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from PIL import Image
from torchvision import transforms, models, datasets
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CROPPED_TEST_DIR = "split_dataset/test"
UNCROPPED_SRC = "dataset_resized"
BATCH_SIZE = 16
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)


class ConvertToRGB:
    def __call__(self, img):
        return img.convert("RGB")


# transform เดียวกับตอน eval ทุกโมเดล
val_tf = transforms.Compose([
    ConvertToRGB(),
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class ListDataset(Dataset):
    def __init__(self, items, transform):
        self.items = items          # [(path, label), ...]
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        return self.transform(Image.open(path)), label


# ======================
# สร้าง test set 2 เวอร์ชัน (specimen เดียวกัน)
# ======================
cropped_folder = datasets.ImageFolder(CROPPED_TEST_DIR)
classes = cropped_folder.classes
num_classes = len(classes)
print("Classes:", classes)

cropped_items, uncropped_items, missing = [], [], []
for crop_path, label in cropped_folder.samples:
    cropped_items.append((crop_path, label))
    stem = Path(crop_path).stem
    cls = classes[label]
    matches = list(Path(UNCROPPED_SRC, cls).glob(stem + ".*"))
    if matches:
        uncropped_items.append((str(matches[0]), label))
    else:
        missing.append(stem)

if missing:
    print(f"เตือน: หาไฟล์ไม่ crop ไม่เจอ {len(missing)} ไฟล์ (ข้าม): {missing[:3]}...")
print(f"cropped test: {len(cropped_items)} | uncropped test: {len(uncropped_items)}")

cropped_loader = DataLoader(ListDataset(cropped_items, val_tf), batch_size=BATCH_SIZE)
uncropped_loader = DataLoader(ListDataset(uncropped_items, val_tf), batch_size=BATCH_SIZE)


# ======================
# โหลดโมเดลทั้ง 3 (สถาปัตยกรรมตรงกับตอนเทรน)
# ======================
def load_efficientnet(ckpt):
    m = models.efficientnet_b0(weights=None)
    m.classifier = nn.Sequential(nn.Dropout(0.4), nn.Linear(m.classifier[1].in_features, num_classes))
    m.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    return m.to(DEVICE)


def load_densenet(ckpt):
    m = models.densenet121(weights=None)
    m.classifier = nn.Sequential(nn.Dropout(0.4), nn.Linear(m.classifier.in_features, num_classes))
    m.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    return m.to(DEVICE)


def load_resnet(ckpt):
    m = models.resnet50(weights=None)
    m.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(m.fc.in_features, num_classes))
    m.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    return m.to(DEVICE)


MODELS = [
    ("EfficientNet-B0", load_efficientnet, "EfficientNetB0_tif_best.pth"),
    ("DenseNet121", load_densenet, "DenseNet121_tif_best.pth"),
    ("ResNet50", load_resnet, "ResNet50_tif_best.pth"),
]


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    preds, labels = [], []
    for x, y in loader:
        out = model(x.to(DEVICE))
        preds.extend(out.argmax(1).cpu().numpy())
        labels.extend(y.numpy())
    preds, labels = np.array(preds), np.array(labels)
    return (preds == labels).mean(), f1_score(labels, preds, average="macro")


# ======================
# รันทั้ง 3 โมเดล
# ======================
rows = []
for name, loader_fn, ckpt in MODELS:
    model = loader_fn(ckpt)
    c_acc, c_f1 = evaluate(model, cropped_loader)
    u_acc, u_f1 = evaluate(model, uncropped_loader)
    rows.append((name, c_acc, u_acc, c_f1, u_f1))
    del model
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

print("\n" + "=" * 78)
print(f"{'Model':<18}{'crop acc':>10}{'uncrop acc':>12}{'drop':>9}{'crop F1':>10}{'uncrop F1':>11}")
print("-" * 78)
for name, c_acc, u_acc, c_f1, u_f1 in rows:
    print(f"{name:<18}{c_acc:>10.4f}{u_acc:>12.4f}{c_acc-u_acc:>9.4f}{c_f1:>10.4f}{u_f1:>11.4f}")
print("=" * 78)

# ======================
# กราฟเทียบ
# ======================
names = [r[0] for r in rows]
c_accs = [r[1] for r in rows]
u_accs = [r[2] for r in rows]
x = np.arange(len(names)); w = 0.35
fig, ax = plt.subplots(figsize=(9, 5))
b1 = ax.bar(x - w / 2, c_accs, w, label="cropped test (matched)", color="tab:green")
b2 = ax.bar(x + w / 2, u_accs, w, label="uncropped test (mismatch)", color="tab:red")
for b in list(b1) + list(b2):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01,
            f"{b.get_height():.3f}", ha="center", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(names)
ax.set_ylim(0, 1.08); ax.set_ylabel("test accuracy")
ax.set_title("Effect of skipping the crop step (train on cropped, test on uncropped)")
ax.legend(); ax.grid(axis="y", alpha=0.3)
fig.savefig("results_uncrop_test.png", dpi=150, bbox_inches="tight")
print("\nบันทึกกราฟ: results_uncrop_test.png")
