"""
crossval.py — Stratified k-fold cross-validation (สำหรับความน่าเชื่อถือของทีสิส)
================================================================================
เทรนโมเดลซ้ำหลายรอบด้วยการแบ่งข้อมูลคนละแบบ (k folds) แล้วรายงานผลเป็น
ค่าเฉลี่ย ± ส่วนเบี่ยงเบนมาตรฐาน — พิสูจน์ว่าผลไม่ได้มาจาก split ที่ฟลุ๊ก
(ต่างจาก trainmodel.py ที่รายงานจาก split เดียว)

ใช้ recipe เดียวกับ trainmodel.py: EfficientNet-B0, 2 เฟส (head -> fine-tune),
mixup, label smoothing, class weights, weighted sampler

การใช้งาน:
  python crossval.py
ผลลัพธ์: results/crossval_results.csv และ results/crossval_summary.png
"""
import copy
import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import f1_score, cohen_kappa_score, matthews_corrcoef

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ======================
# CONFIG (ให้ตรงกับ trainmodel.py)
# ======================
SOURCE_DIR = "cropped_resized"   # โฟลเดอร์รวมทุกคลาส (crop + resize แล้ว ไม่ใช่ split_dataset)
RESULTS_DIR = "results"
N_FOLDS = 5
SEED = 42

BATCH_SIZE = 16
LR_HEAD = 1e-3
LR_BACKBONE = 1e-5
LR_HEAD_PHASE2 = 1e-4
WEIGHT_DECAY = 1e-4
EPOCHS_HEAD = 10
EPOCHS_FINETUNE = 60
PATIENCE = 10
UNFREEZE_LAST_N = 3
LABEL_SMOOTHING = 0.1
MIXUP_ALPHA = 0.2
VAL_FRACTION = 0.15              # แบ่ง val ออกจาก train ในแต่ละ fold ไว้ early stopping

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(RESULTS_DIR, exist_ok=True)


def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class ConvertToRGB:
    def __call__(self, img):
        return img.convert("RGB")


train_transform = transforms.Compose([
    ConvertToRGB(),
    transforms.Resize((256, 256)),
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.2),
    transforms.RandomRotation(20),
    transforms.RandAugment(num_ops=2, magnitude=7),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.25),
])

eval_transform = transforms.Compose([
    ConvertToRGB(),
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def build_model(num_classes):
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    for p in model.features.parameters():
        p.requires_grad = False
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(nn.Dropout(0.4), nn.Linear(in_features, num_classes))
    return model


def unfreeze_last_blocks(model, n):
    total = len(model.features)
    for i in range(total - n, total):
        for p in model.features[i].parameters():
            p.requires_grad = True


def mixup(x, y, alpha):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    idx = torch.randperm(x.size(0)).to(x.device)
    return lam * x + (1 - lam) * x[idx], y, y[idx], lam


def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        mx, ya, yb, lam = mixup(x, y, MIXUP_ALPHA)
        out = model(mx)
        loss = lam * criterion(out, ya) + (1 - lam) * criterion(out, yb)
        loss.backward()
        optimizer.step()


@torch.no_grad()
def evaluate_loss(model, loader, criterion):
    model.eval()
    total_loss, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        total_loss += criterion(model(x), y).item() * x.size(0)
        n += x.size(0)
    return total_loss / n


@torch.no_grad()
def predict(model, loader):
    model.eval()
    preds, labels = [], []
    for x, y in loader:
        x = x.to(DEVICE)
        preds.extend(model(x).argmax(dim=1).cpu().numpy())
        labels.extend(y.numpy())
    return np.array(preds), np.array(labels)


def run_phase(model, loader_tr, loader_va, optimizer, scheduler, criterion, epochs, state):
    """เทรน 1 เฟส คืน best_state/best_val_loss ที่อัปเดตแล้ว (early stopping)"""
    for _ in range(epochs):
        train_one_epoch(model, loader_tr, optimizer, criterion)
        val_loss = evaluate_loss(model, loader_va, criterion)
        scheduler.step()
        if val_loss < state["best_val_loss"]:
            state["best_val_loss"] = val_loss
            state["best_state"] = copy.deepcopy(model.state_dict())
            state["wait"] = 0
        else:
            state["wait"] += 1
            if state["wait"] >= PATIENCE:
                break
    return state


def train_fold(ds_train, ds_eval, tr_idx, va_idx, te_idx, num_classes, class_weights):
    model = build_model(num_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(DEVICE),
                                    label_smoothing=LABEL_SMOOTHING)

    # sampler ให้คลาสน้อยถูกสุ่มบ่อยขึ้น (ตาม train ของ fold นี้)
    tr_labels = [ds_train.samples[i][1] for i in tr_idx]
    counts = np.bincount(tr_labels, minlength=num_classes)
    weights = [1.0 / counts[l] for l in tr_labels]
    sampler = WeightedRandomSampler(weights, num_samples=len(tr_idx), replacement=True)

    loader_tr = DataLoader(Subset(ds_train, tr_idx), batch_size=BATCH_SIZE,
                           sampler=sampler, num_workers=0)
    loader_va = DataLoader(Subset(ds_eval, va_idx), batch_size=BATCH_SIZE,
                           shuffle=False, num_workers=0)
    loader_te = DataLoader(Subset(ds_eval, te_idx), batch_size=BATCH_SIZE,
                           shuffle=False, num_workers=0)

    state = {"best_val_loss": float("inf"), "best_state": copy.deepcopy(model.state_dict()), "wait": 0}

    # เฟส 1: head
    opt = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                      lr=LR_HEAD, weight_decay=WEIGHT_DECAY)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS_HEAD)
    state = run_phase(model, loader_tr, loader_va, opt, sch, criterion, EPOCHS_HEAD, state)

    # เฟส 2: fine-tune
    model.load_state_dict(state["best_state"])
    unfreeze_last_blocks(model, UNFREEZE_LAST_N)
    state["wait"] = 0
    backbone = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("features")]
    head = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("classifier")]
    opt = optim.AdamW([{"params": backbone, "lr": LR_BACKBONE},
                       {"params": head, "lr": LR_HEAD_PHASE2}], weight_decay=WEIGHT_DECAY)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS_FINETUNE)
    state = run_phase(model, loader_tr, loader_va, opt, sch, criterion, EPOCHS_FINETUNE, state)

    model.load_state_dict(state["best_state"])
    preds, labels = predict(model, loader_te)
    return {
        "accuracy": float((preds == labels).mean()),
        "macro_f1": f1_score(labels, preds, average="macro"),
        "cohen_kappa": cohen_kappa_score(labels, preds),
        "mcc": matthews_corrcoef(labels, preds),
    }


def main():
    set_seed(SEED)
    print("Device:", DEVICE)

    # ImageFolder 2 ตัว: ตัวหนึ่ง augment (train) อีกตัวไม่ augment (val/test)
    ds_train = datasets.ImageFolder(SOURCE_DIR, transform=train_transform)
    ds_eval = datasets.ImageFolder(SOURCE_DIR, transform=eval_transform)
    classes = ds_train.classes
    num_classes = len(classes)
    labels_all = np.array([lab for _, lab in ds_train.samples])
    print(f"Classes: {classes} | total images: {len(labels_all)}")

    # class weights รวม (ใช้ค่าเดียวทุก fold เพื่อความเรียบง่าย)
    counts_all = np.bincount(labels_all, minlength=num_classes).astype(float)
    class_weights = torch.tensor(counts_all.sum() / (num_classes * counts_all), dtype=torch.float)

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    fold_metrics = []
    for fold, (trainval_idx, te_idx) in enumerate(skf.split(np.zeros(len(labels_all)), labels_all), 1):
        # แบ่ง val ออกจาก train ของ fold นี้ไว้ early stopping (stratified)
        tr_idx, va_idx = train_test_split(
            trainval_idx, test_size=VAL_FRACTION, random_state=SEED,
            stratify=labels_all[trainval_idx])
        print(f"\n===== Fold {fold}/{N_FOLDS} | train={len(tr_idx)} val={len(va_idx)} test={len(te_idx)} =====")
        m = train_fold(ds_train, ds_eval, list(tr_idx), list(va_idx), list(te_idx),
                       num_classes, class_weights)
        m["fold"] = fold
        fold_metrics.append(m)
        print(f"Fold {fold}: acc={m['accuracy']:.4f} macroF1={m['macro_f1']:.4f} "
              f"kappa={m['cohen_kappa']:.4f} mcc={m['mcc']:.4f}")

    # ======================
    # สรุปผล mean +/- std
    # ======================
    metric_names = ["accuracy", "macro_f1", "cohen_kappa", "mcc"]
    summary = {k: (np.mean([m[k] for m in fold_metrics]),
                   np.std([m[k] for m in fold_metrics])) for k in metric_names}

    print("\n========== CROSS-VALIDATION SUMMARY ==========")
    for k in metric_names:
        mean, std = summary[k]
        print(f"{k:<14}: {mean:.4f} +/- {std:.4f}")

    # --- บันทึก CSV ---
    csv_path = f"{RESULTS_DIR}/crossval_results.csv"
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("fold," + ",".join(metric_names) + "\n")
        for m in fold_metrics:
            f.write(f"{m['fold']}," + ",".join(f"{m[k]:.4f}" for k in metric_names) + "\n")
        f.write("mean," + ",".join(f"{summary[k][0]:.4f}" for k in metric_names) + "\n")
        f.write("std," + ",".join(f"{summary[k][1]:.4f}" for k in metric_names) + "\n")

    # --- รูปสรุป: boxplot ต่อเมตริก ---
    fig, ax = plt.subplots(figsize=(8, 5))
    data = [[m[k] for m in fold_metrics] for k in metric_names]
    ax.boxplot(data, tick_labels=metric_names, showmeans=True)
    for i, k in enumerate(metric_names, 1):
        ys = [m[k] for m in fold_metrics]
        ax.scatter([i] * len(ys), ys, color="tab:blue", alpha=0.6, zorder=3)
    ax.set_ylim(0, 1.05); ax.set_ylabel("score")
    ax.set_title(f"{N_FOLDS}-fold cross-validation (n={len(labels_all)})")
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(f"{RESULTS_DIR}/crossval_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\nบันทึกผลไว้ที่:\n  - {csv_path}\n  - {RESULTS_DIR}/crossval_summary.png")


if __name__ == "__main__":
    main()
