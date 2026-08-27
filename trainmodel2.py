import copy
import os
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from collections import Counter
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import (
    classification_report, confusion_matrix,
    cohen_kappa_score, matthews_corrcoef, roc_auc_score,
)
from sklearn.manifold import TSNE

import matplotlib
matplotlib.use("Agg")   # เซฟรูปเป็นไฟล์ ไม่ต้องเปิดหน้าต่าง GUI
import matplotlib.pyplot as plt

# ======================
# CONFIG (DenseNet121)
# ======================
# เทรนบนภาพเต็ม (ไม่ crop) โดยตั้งใจ — แอปรับอัปโหลดภาพเต็ม ถ้าเทรนบนภาพ crop
# แล้วเอาภาพเต็มไปทำนาย accuracy ตกจาก 0.975 -> 0.650 (ดู results_uncrop_test.png)
# train/test ต้องเป็น distribution เดียวกัน
DATA_DIR = "split_dataset_nocrop"
RESULTS_DIR = "results_densenet"

BATCH_SIZE = 16
LR_HEAD = 1e-3          # LR สูงสำหรับ head (เฟส 1)
LR_BACKBONE = 1e-4      # LR backbone (เฟส 2) — เดิม 1e-5 ต่ำไปจน backbone แทบไม่ขยับ
LR_HEAD_PHASE2 = 1e-4   # LR head ตอน fine-tune (เฟส 2)
WEIGHT_DECAY = 1e-4
ETA_MIN = 1e-7          # LR ต่ำสุดของ cosine — กัน LR ลงถึง 0 แล้วหยุดเรียนกลางคัน

EPOCHS_HEAD = 10        # เฟส 1: เทรนแค่ head
EPOCHS_FINETUNE = 120   # เฟส 2: fine-tune ทั้งโมเดล (เดิม 60 — ยังไม่ converge)
PATIENCE = 15           # val มีแค่ 40 รูป (ละเอียด 2.5%) ต้องเผื่อ noise

# DenseNet121 features เป็น Sequential 12 ตัว (index 0-11): conv0, norm0, relu0,
# pool0, denseblock1, transition1, denseblock2, transition2, denseblock3,
# transition3, denseblock4, norm5
# UNFREEZE_LAST_N = 8 -> ปลดล็อก denseblock1 เป็นต้นไป (conv0/norm0 ยัง freeze)
# = 99.86% ของพารามิเตอร์ เทียบเท่า EfficientNet ที่ N=5 (98.36%)
UNFREEZE_LAST_N = 8
LABEL_SMOOTHING = 0.1
USE_MIXUP = False       # ปิด — val loss ต่ำกว่า train loss แปลว่า regularize แรงเกิน
MIXUP_ALPHA = 0.2
DROPOUT = 0.2                 # เดิม 0.4
RANDAUGMENT_MAGNITUDE = 5     # เดิม 7
RANDOM_ERASING_P = 0.1        # เดิม 0.25
USE_WEIGHTED_SAMPLER = False  # ข้อมูลสมดุลพอดี (80/คลาส) sampler แบบคืนที่ทำให้เสียข้อมูล
USE_CLASS_WEIGHTS = True      # ใช้เฉพาะตอนข้อมูลไม่สมดุลจริง (เช็กอัตโนมัติด้านล่าง)
SEED = 42                    # fix seed ให้ผลรันซ้ำได้ (reproducibility)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)


# ======================
# REPRODUCIBILITY
# ======================
def set_seed(seed):
    """ล็อกความสุ่มทุกที่ ให้เทรนซ้ำได้ผลเดิม"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(SEED)


# ======================
# CONVERT TIF TO RGB
# ======================
class ConvertToRGB:
    def __call__(self, img):
        return img.convert("RGB")


# ======================
# TRANSFORMS (augmentation แรงขึ้นเพื่อกัน overfit)
# ======================
train_transform = transforms.Compose([
    ConvertToRGB(),
    transforms.Resize((256, 256)),
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),   # crop หลากหลายขึ้น
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.2),                  # แมลงพลิกได้ทุกทิศ
    transforms.RandomRotation(20),
    transforms.RandAugment(num_ops=2, magnitude=RANDAUGMENT_MAGNITUDE),  # augmentation อัตโนมัติ
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
    transforms.RandomErasing(p=RANDOM_ERASING_P),          # ลบบางส่วนของภาพ กัน overfit
])

val_test_transform = transforms.Compose([
    ConvertToRGB(),
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])


# ======================
# DATASET
# ======================
train_ds = datasets.ImageFolder(root=f"{DATA_DIR}/train", transform=train_transform)
val_ds = datasets.ImageFolder(root=f"{DATA_DIR}/val", transform=val_test_transform)
test_ds = datasets.ImageFolder(root=f"{DATA_DIR}/test", transform=val_test_transform)

classes = train_ds.classes
num_classes = len(classes)

# --- นับจำนวนรูปต่อ class เพื่อดู imbalance ---
label_counts = Counter([label for _, label in train_ds.samples])
print("Classes:", classes)
print("Num classes:", num_classes)
print("Train per class:", {classes[k]: v for k, v in sorted(label_counts.items())})
print("Train:", len(train_ds), "| Val:", len(val_ds), "| Test:", len(test_ds))

# --- WeightedRandomSampler: ให้ class น้อยถูกสุ่มมาบ่อยขึ้น ---
if USE_WEIGHTED_SAMPLER:
    class_weights_sampler = [1.0 / label_counts[label] for _, label in train_ds.samples]
    sampler = WeightedRandomSampler(
        weights=class_weights_sampler,
        num_samples=len(train_ds),
        replacement=True
    )
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0)
else:
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)


# ======================
# MODEL (DenseNet121)
# ======================
def build_densenet121(num_classes):
    model = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)

    # เริ่มต้น freeze ทั้งหมด (เฟส 1 เทรนแค่ head)
    for param in model.features.parameters():
        param.requires_grad = False

    # DenseNet classifier เป็น nn.Linear ตัวเดียว (ไม่ใช่ Sequential เหมือน EfficientNet)
    in_features = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=DROPOUT),
        nn.Linear(in_features, num_classes)
    )
    return model


def unfreeze_last_blocks(model, n):
    """ปลดล็อก n block สุดท้ายของ DenseNet features ให้เทรนได้"""
    # model.features เป็น Sequential ของ 12 block (index 0-11)
    total = len(model.features)
    for i in range(total - n, total):
        for param in model.features[i].parameters():
            param.requires_grad = True
    print(f"Unfrozen feature blocks {total - n} to {total - 1}")


model = build_densenet121(num_classes).to(DEVICE)


# ======================
# CLASS WEIGHTS สำหรับ loss
# ======================
# ข้อมูลชุดนี้สมดุลพอดี (80 รูป/คลาส) -> weight ออกมา 1.0 ทุกคลาส คือไม่มีผลอะไร
# จึงเช็กก่อนว่าไม่สมดุลจริงหรือเปล่า ค่อยใส่ เผื่อวันหลังเปลี่ยนไปใช้ข้อมูลที่เอียง
counts = torch.tensor(
    [label_counts[i] for i in range(num_classes)], dtype=torch.float
)
imbalance_ratio = float(counts.max() / counts.min())

if USE_CLASS_WEIGHTS and imbalance_ratio > 1.2:
    class_weights = (counts.sum() / (num_classes * counts)).to(DEVICE)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=LABEL_SMOOTHING
    )
    print(f"ใช้ class weights (imbalance ratio = {imbalance_ratio:.2f})")
else:
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    print(f"ไม่ใช้ class weights (imbalance ratio = {imbalance_ratio:.2f} ถือว่าสมดุล)")


# ======================
# MIXUP
# ======================
def mixup_data(x, y, alpha):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    index = torch.randperm(x.size(0)).to(x.device)
    mixed_x = lam * x + (1 - lam) * x[index]
    return mixed_x, y, y[index], lam


def mixup_criterion(crit, pred, y_a, y_b, lam):
    return lam * crit(pred, y_a) + (1 - lam) * crit(pred, y_b)


# ======================
# TRAIN / EVAL FUNCTIONS
# ======================
def train_one_epoch(model, loader, optimizer, use_mixup):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()

        if use_mixup:
            x, y_a, y_b, lam = mixup_data(x, y, MIXUP_ALPHA)
            outputs = model(x)
            loss = mixup_criterion(criterion, outputs, y_a, y_b, lam)
        else:
            outputs = model(x)
            loss = criterion(outputs, y)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * x.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == y).sum().item()   # acc โดยประมาณตอน mixup
        total += y.size(0)

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        outputs = model(x)
        loss = criterion(outputs, y)
        running_loss += loss.item() * x.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)
    return running_loss / total, correct / total


# ======================
# TRAIN LOOP (2 เฟส)
# ======================
best_val_loss = float("inf")
best_state = copy.deepcopy(model.state_dict())
wait = 0

# เก็บประวัติทุก epoch ไว้พล็อต learning curve
history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": [], "phase": []}


def run_phase(optimizer, scheduler, epochs, use_mixup, phase_name):
    global best_val_loss, best_state, wait
    for epoch in range(epochs):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, use_mixup)
        val_loss, val_acc = evaluate(model, val_loader)
        scheduler.step()

        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"[{phase_name}] Epoch [{epoch+1}/{epochs}] "
            f"lr={lr_now:.2e} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(lr_now)
        history["phase"].append(phase_name)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
            torch.save(best_state, "DenseNet121_tif_best.pth")
            with open("classes.txt", "w", encoding="utf-8") as f:
                for c in classes:
                    f.write(c + "\n")
            print("  -> Saved best model")
        else:
            wait += 1
            if wait >= PATIENCE:
                print("  -> Early stopping")
                return True
    return False


# --- เฟส 1: เทรนแค่ head ---
print("\n===== PHASE 1: train head only =====")
optimizer = optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LR_HEAD, weight_decay=WEIGHT_DECAY
)
scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=EPOCHS_HEAD, eta_min=ETA_MIN
)
stopped = run_phase(optimizer, scheduler, EPOCHS_HEAD, USE_MIXUP, "HEAD")

# --- เฟส 2: ปลดล็อก backbone แล้ว fine-tune ทั้งโมเดล ---
print("\n===== PHASE 2: fine-tune backbone =====")
model.load_state_dict(best_state)        # โหลด head ที่ดีที่สุดก่อน
unfreeze_last_blocks(model, UNFREEZE_LAST_N)
wait = 0                                  # reset early stopping counter

# discriminative LR: backbone ต่ำ, head สูงกว่า
backbone_params = [p for n, p in model.named_parameters()
                   if p.requires_grad and n.startswith("features")]
head_params = [p for n, p in model.named_parameters()
               if p.requires_grad and n.startswith("classifier")]

optimizer = optim.AdamW([
    {"params": backbone_params, "lr": LR_BACKBONE},
    {"params": head_params, "lr": LR_HEAD_PHASE2},
], weight_decay=WEIGHT_DECAY)
scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=EPOCHS_FINETUNE, eta_min=ETA_MIN
)
run_phase(optimizer, scheduler, EPOCHS_FINETUNE, USE_MIXUP, "FT")


# ======================
# VISUALIZATION HELPERS (สำหรับทำทีสิส)
# ======================
os.makedirs(RESULTS_DIR, exist_ok=True)

# ค่า normalize เดียวกับตอนเทรน ใช้แปลง tensor กลับเป็นภาพดูตาได้
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def denormalize(t):
    """tensor (3,H,W) ที่ normalize แล้ว -> ภาพ numpy (H,W,3) ช่วง 0..1"""
    return (t.cpu() * _STD + _MEAN).clamp(0, 1).permute(1, 2, 0).numpy()


def plot_learning_curves(hist, path):
    n = len(hist["train_loss"])
    xs = list(range(1, n + 1))
    ft_start = hist["phase"].index("FT") + 1 if "FT" in hist["phase"] else None

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(xs, hist["train_loss"], "-o", ms=3, label="train")
    axes[0].plot(xs, hist["val_loss"], "-o", ms=3, label="val")
    axes[0].set_title("Loss per epoch"); axes[0].set_ylabel("loss")
    axes[1].plot(xs, hist["train_acc"], "-o", ms=3, label="train")
    axes[1].plot(xs, hist["val_acc"], "-o", ms=3, label="val")
    axes[1].set_title("Accuracy per epoch"); axes[1].set_ylabel("accuracy")
    for ax in axes:
        ax.set_xlabel("epoch"); ax.legend(); ax.grid(alpha=0.3)
        if ft_start:
            ax.axvline(ft_start - 0.5, ls="--", c="gray", lw=1)
            ax.text(ft_start - 0.5, ax.get_ylim()[1], " fine-tune start",
                    va="top", ha="left", c="gray", fontsize=8)
    fig.suptitle("Learning Curves (DenseNet121)")
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


def plot_confusion(cm, class_names, path, normalize=False):
    m = cm.astype(float)
    title = "Confusion Matrix"
    if normalize:
        m = m / m.sum(axis=1, keepdims=True).clip(min=1)
        title += " (normalized by true class)"
    fig, ax = plt.subplots(figsize=(1.5 * len(class_names) + 2, 1.4 * len(class_names) + 2))
    im = ax.imshow(m, cmap="Blues")
    ax.set_xticks(range(len(class_names))); ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names))); ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    thresh = m.max() / 2 if m.max() > 0 else 0.5
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            txt = f"{m[i, j]:.2f}" if normalize else f"{int(round(m[i, j]))}"
            ax.text(j, i, txt, ha="center", va="center",
                    color="white" if m[i, j] > thresh else "black", fontsize=9)
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


def plot_per_class_metrics(report_dict, class_names, path):
    prec = [report_dict[c]["precision"] for c in class_names]
    rec = [report_dict[c]["recall"] for c in class_names]
    f1 = [report_dict[c]["f1-score"] for c in class_names]
    x = np.arange(len(class_names)); w = 0.25
    fig, ax = plt.subplots(figsize=(1.8 * len(class_names) + 2, 5))
    ax.bar(x - w, prec, w, label="precision")
    ax.bar(x, rec, w, label="recall")
    ax.bar(x + w, f1, w, label="f1-score")
    ax.set_xticks(x); ax.set_xticklabels(class_names, rotation=30, ha="right")
    ax.set_ylim(0, 1.08); ax.set_ylabel("score"); ax.set_title("Per-class metrics (test set)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


def plot_sample_predictions(net, dataset, class_names, path, per_class=3):
    net.eval()
    idx_by_class = {c: [] for c in range(len(class_names))}
    for i, (_, lab) in enumerate(dataset.samples):
        if len(idx_by_class[lab]) < per_class:
            idx_by_class[lab].append(i)
    rows, cols = len(class_names), per_class
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
    axes = np.array(axes).reshape(rows, cols)
    for r in range(rows):
        for c in range(cols):
            ax = axes[r][c]; ax.axis("off")
            if c >= len(idx_by_class[r]):
                continue
            img_t, true = dataset[idx_by_class[r][c]]
            with torch.no_grad():
                prob = F.softmax(net(img_t.unsqueeze(0).to(DEVICE)), dim=1)[0]
            pred = int(prob.argmax()); conf = float(prob[pred])
            ax.imshow(denormalize(img_t))
            ax.set_title(f"T: {class_names[true]}\nP: {class_names[pred]} ({conf:.2f})",
                         color="green" if pred == true else "red", fontsize=8)
    fig.suptitle("Sample predictions (green = correct, red = wrong)")
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


class GradCAM:
    """Grad-CAM: หา heatmap ว่าโมเดลให้ความสำคัญกับพื้นที่ไหนของภาพ"""
    def __init__(self, net, target_layer):
        self.net = net
        self.activation = None
        self.handle = target_layer.register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        self.activation = out

    def remove(self):
        self.handle.remove()

    def __call__(self, img_t, class_idx=None):
        self.net.eval()
        x = img_t.unsqueeze(0).to(DEVICE).clone().requires_grad_(True)
        logits = self.net(x)
        if class_idx is None:
            class_idx = int(logits.argmax(1))
        grads = torch.autograd.grad(logits[0, class_idx], self.activation)[0]
        acts = self.activation.detach()[0]           # (C,h,w)
        weights = grads.detach()[0].mean(dim=(1, 2))  # (C,)
        cam = torch.relu((weights[:, None, None] * acts).sum(0))
        cam = cam / (cam.max() + 1e-8)
        cam = F.interpolate(cam[None, None], size=(x.shape[2], x.shape[3]),
                            mode="bilinear", align_corners=False)[0, 0]
        return cam.cpu().numpy(), class_idx


def plot_gradcam_per_class(net, dataset, class_names, path):
    # ชั้นสุดท้ายของ DenseNet features คือ norm5 (features[-1])
    cam = GradCAM(net, net.features[-1])
    rows = len(class_names)
    fig, axes = plt.subplots(rows, 2, figsize=(6, 3 * rows))
    axes = np.array(axes).reshape(rows, 2)
    for r in range(rows):
        idx = next(i for i, (_, lab) in enumerate(dataset.samples) if lab == r)
        img_t, true = dataset[idx]
        heat, pred = cam(img_t)
        base = denormalize(img_t)
        axes[r][0].imshow(base); axes[r][0].axis("off")
        axes[r][0].set_title(f"{class_names[true]} (input)", fontsize=9)
        axes[r][1].imshow(base); axes[r][1].imshow(heat, cmap="jet", alpha=0.5)
        axes[r][1].axis("off")
        axes[r][1].set_title(f"Grad-CAM -> {class_names[pred]}", fontsize=9,
                             color="green" if pred == true else "red")
    cam.remove()
    fig.suptitle("Grad-CAM (last conv block): where the model looks")
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


def plot_gradcam_layers(net, dataset, class_names, path, layer_idxs=(4, 6, 8, 10)):
    # DenseNet: features[4,6,8,10] = denseblock1..4 (ตื้น -> ลึก)
    sample_idx = [next(i for i, (_, lab) in enumerate(dataset.samples) if lab == r)
                  for r in range(len(class_names))]
    rows, cols = len(sample_idx), len(layer_idxs) + 1
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
    axes = np.array(axes).reshape(rows, cols)
    cams = [GradCAM(net, net.features[k]) for k in layer_idxs]
    for r, idx in enumerate(sample_idx):
        img_t, true = dataset[idx]
        base = denormalize(img_t)
        axes[r][0].imshow(base); axes[r][0].axis("off")
        axes[r][0].set_title(f"{class_names[true]}", fontsize=9)
        for ci, (k, cam) in enumerate(zip(layer_idxs, cams), start=1):
            heat, _ = cam(img_t)
            axes[r][ci].imshow(base); axes[r][ci].imshow(heat, cmap="jet", alpha=0.5)
            axes[r][ci].axis("off")
            if r == 0:
                axes[r][ci].set_title(f"features[{k}]", fontsize=9)
    for cam in cams:
        cam.remove()
    fig.suptitle("Grad-CAM across layers (shallow -> deep)")
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


@torch.no_grad()
def extract_features(net, loader):
    """ดึง feature ชั้นก่อน classifier (1024 มิติของ DenseNet121) ไว้ทำ t-SNE"""
    net.eval()
    feats, labs = [], []
    for x, y in loader:
        x = x.to(DEVICE)
        # DenseNet forward: features -> relu -> adaptive avg pool -> flatten
        f = F.relu(net.features(x))
        f = F.adaptive_avg_pool2d(f, (1, 1))
        f = torch.flatten(f, 1)
        feats.append(f.cpu().numpy())
        labs.append(y.numpy())
    return np.concatenate(feats), np.concatenate(labs)


def plot_tsne(feats, labs, class_names, path):
    """ฉาย feature เป็น 2 มิติด้วย t-SNE ดูว่าโมเดลแยกคลาสได้ดีแค่ไหน"""
    n = len(feats)
    perp = max(5, min(30, n // 4))   # perplexity ต้องน้อยกว่าจำนวนจุด
    emb = TSNE(n_components=2, perplexity=perp, init="pca",
               random_state=SEED).fit_transform(feats)
    fig, ax = plt.subplots(figsize=(7, 6))
    for c in range(len(class_names)):
        m = labs == c
        ax.scatter(emb[m, 0], emb[m, 1], s=25, alpha=0.75, label=class_names[c])
    ax.set_title("t-SNE of test features (before classifier)")
    ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


# ======================
# LOAD BEST & TEST + สร้างผลลัพธ์สำหรับทีสิส
# ======================
model.load_state_dict(best_state)
print("\nLoaded best model")

model.eval()
all_preds, all_labels, all_probs = [], [], []
with torch.no_grad():
    for x, y in test_loader:
        x = x.to(DEVICE)
        prob = F.softmax(model(x), dim=1)
        all_probs.append(prob.cpu().numpy())
        all_preds.extend(prob.argmax(dim=1).cpu().numpy())
        all_labels.extend(y.numpy())

all_probs = np.concatenate(all_probs)
all_preds = np.array(all_preds)
all_labels = np.array(all_labels)

report_txt = classification_report(all_labels, all_preds, target_names=classes, digits=4)
report_dict = classification_report(all_labels, all_preds, target_names=classes, output_dict=True)
cm = confusion_matrix(all_labels, all_preds)

# --- เมตริกรวมที่แข็งกว่า accuracy อย่างเดียว ---
test_acc = float((all_preds == all_labels).mean())
macro_f1 = report_dict["macro avg"]["f1-score"]
weighted_f1 = report_dict["weighted avg"]["f1-score"]
kappa = cohen_kappa_score(all_labels, all_preds)          # ความสอดคล้องเทียบการเดา
mcc = matthews_corrcoef(all_labels, all_preds)            # ทนต่อ imbalance
try:
    auc_macro = roc_auc_score(all_labels, all_probs, multi_class="ovr", average="macro")
except ValueError:
    auc_macro = float("nan")   # เกิดได้ถ้าบางคลาสไม่มีในชุดทดสอบ

metrics_summary = (
    f"Model: DenseNet121\n"
    f"Test accuracy : {test_acc:.4f}\n"
    f"Macro F1      : {macro_f1:.4f}\n"
    f"Weighted F1   : {weighted_f1:.4f}\n"
    f"Cohen's Kappa : {kappa:.4f}\n"
    f"MCC           : {mcc:.4f}\n"
    f"ROC-AUC (macro, ovr): {auc_macro:.4f}\n"
)

print("\nClassification Report:")
print(report_txt)
print("Confusion Matrix:")
print(cm)
print("\n=== Summary metrics ===")
print(metrics_summary)

# --- บันทึกไฟล์ตัวเลข ---
with open(f"{RESULTS_DIR}/classification_report.txt", "w", encoding="utf-8") as f:
    f.write(f"{metrics_summary}\n{report_txt}\n\nConfusion Matrix:\n{cm}\n")
with open(f"{RESULTS_DIR}/history.json", "w", encoding="utf-8") as f:
    json.dump(history, f, indent=2)
with open(f"{RESULTS_DIR}/metrics_summary.json", "w", encoding="utf-8") as f:
    json.dump({"model": "DenseNet121", "accuracy": test_acc, "macro_f1": macro_f1,
               "weighted_f1": weighted_f1, "cohen_kappa": kappa, "mcc": mcc,
               "roc_auc_macro_ovr": auc_macro}, f, indent=2)

# --- สร้างรูปทั้งหมด ---
print("กำลังสร้างรูปผลลัพธ์...")
plot_learning_curves(history, f"{RESULTS_DIR}/learning_curves.png")
plot_confusion(cm, classes, f"{RESULTS_DIR}/confusion_matrix.png", normalize=False)
plot_confusion(cm, classes, f"{RESULTS_DIR}/confusion_matrix_normalized.png", normalize=True)
plot_per_class_metrics(report_dict, classes, f"{RESULTS_DIR}/per_class_metrics.png")
plot_sample_predictions(model, test_ds, classes, f"{RESULTS_DIR}/sample_predictions.png")
plot_gradcam_per_class(model, test_ds, classes, f"{RESULTS_DIR}/gradcam_per_class.png")
plot_gradcam_layers(model, test_ds, classes, f"{RESULTS_DIR}/gradcam_layers.png")

# t-SNE ของ feature ชุดทดสอบ
feats, labs = extract_features(model, test_loader)
plot_tsne(feats, labs, classes, f"{RESULTS_DIR}/tsne_features.png")

print(f"\nเสร็จ! บันทึกผลลัพธ์ทั้งหมดไว้ที่โฟลเดอร์ '{RESULTS_DIR}/':")
for fn in ["learning_curves.png", "confusion_matrix.png", "confusion_matrix_normalized.png",
           "per_class_metrics.png", "sample_predictions.png", "gradcam_per_class.png",
           "gradcam_layers.png", "tsne_features.png",
           "classification_report.txt", "metrics_summary.json", "history.json"]:
    print(f"  - {RESULTS_DIR}/{fn}")
