import random
import shutil
from pathlib import Path

# ======================
# CONFIG
# ======================
SOURCE_DIR = Path("cropped_resized")  # โฟลเดอร์ต้นทาง (crop ปีก + ย่อขนาดเท่ากันแล้ว): <class>/<image>
OUTPUT_DIR = Path("split_dataset")  # โฟลเดอร์ปลายทาง ให้ตรงกับ DATA_DIR ใน trainmodel.py
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1                     # ที่เหลือ (1 - train - val) เป็น test
SEED = 42                           # ล็อก seed ให้แบ่งซ้ำได้ผลเหมือนเดิม
IMAGE_EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}


def split_dataset():
    random.seed(SEED)

    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)   # ลบผลแบ่งเก่าออกก่อน กันไฟล์ปนกัน

    class_dirs = [d for d in sorted(SOURCE_DIR.iterdir()) if d.is_dir()]
    if not class_dirs:
        raise SystemExit(f"ไม่พบโฟลเดอร์คลาสใน {SOURCE_DIR.resolve()}")

    summary = []
    for class_dir in class_dirs:
        images = sorted(
            f for f in class_dir.iterdir()
            if f.is_file() and f.suffix.lower() in IMAGE_EXTS
        )
        random.shuffle(images)

        n = len(images)
        n_train = int(n * TRAIN_RATIO)
        n_val = int(n * VAL_RATIO)
        splits = {
            "train": images[:n_train],
            "val": images[n_train:n_train + n_val],
            "test": images[n_train + n_val:],
        }

        for split_name, files in splits.items():
            dest = OUTPUT_DIR / split_name / class_dir.name
            dest.mkdir(parents=True, exist_ok=True)
            for f in files:
                shutil.copy2(f, dest / f.name)

        summary.append((class_dir.name, n, *(len(splits[s]) for s in ("train", "val", "test"))))

    print(f"{'class':<25} {'total':>5} {'train':>5} {'val':>5} {'test':>5}")
    for name, n, tr, va, te in summary:
        print(f"{name:<25} {n:>5} {tr:>5} {va:>5} {te:>5}")
    print(f"\nเสร็จแล้ว: บันทึกไว้ที่ {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    split_dataset()
