"""
resize_images.py — ปรับขนาดภาพทุกคลาสให้เท่ากัน
=================================================
ในดาต้าเซ็ตนี้ภาพกำลังขยาย 4X (mahasarakhamense, oxystoma) มีขนาด 4912x3684
ส่วนอีก 2 คลาส (guttifer, peregrinus) ขนาด 491x368 — อัตราส่วนเท่ากันพอดี

สคริปต์นี้ย่อภาพที่ใหญ่กว่าเป้าหมายให้เหลือ TARGET_SIZE (ค่าเริ่มต้น 491x368)
ภาพที่ขนาดเท่าเป้าหมายอยู่แล้วจะคัดลอกผ่านไปเฉยๆ โครงสร้างโฟลเดอร์คงเดิม

การใช้งาน:
  python resize_images.py                      # dataset -> dataset_resized
  python resize_images.py --in_dir cropped_dataset --out_dir cropped_resized
"""
import os
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"   # ปิด warning TIFF tag ที่ไม่เกี่ยว

import argparse
import shutil
from pathlib import Path

import cv2

EXTS = {".tif", ".tiff", ".jpg", ".jpeg", ".png", ".bmp"}
TARGET_W, TARGET_H = 491, 368   # ขนาดของ 2 คลาสที่เล็กกว่า -> ใช้เป็นมาตรฐาน


def resize_dataset(in_dir, out_dir, target_w, target_h):
    in_base, out_base = Path(in_dir), Path(out_dir)
    if not in_base.exists():
        raise SystemExit(f"ไม่พบโฟลเดอร์ต้นทาง: {in_base.resolve()}")

    files = sorted(p for p in in_base.rglob("*") if p.suffix.lower() in EXTS)
    n_resized, n_copied, n_fail = 0, 0, 0

    for p in files:
        rel = p.relative_to(in_base)
        dest = out_base / rel
        dest.parent.mkdir(parents=True, exist_ok=True)

        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is None:
            print(f"  อ่านไม่ได้ ข้าม: {rel}")
            n_fail += 1
            continue

        h, w = img.shape[:2]
        if (w, h) == (target_w, target_h):
            shutil.copy2(p, dest)   # ขนาดตรงเป้าหมายอยู่แล้ว ไม่ต้องแปลง
            n_copied += 1
        else:
            # ย่อ -> INTER_AREA (คมสุด), ขยาย -> INTER_CUBIC (เนียนกว่า)
            enlarging = target_w * target_h > w * h
            interp = cv2.INTER_CUBIC if enlarging else cv2.INTER_AREA
            resized = cv2.resize(img, (target_w, target_h), interpolation=interp)
            cv2.imwrite(str(dest), resized)
            n_resized += 1

    print(f"\nเสร็จ: total={len(files)}  resized={n_resized}  copied={n_copied}  fail={n_fail}")
    print(f"ทุกภาพขนาด {target_w}x{target_h} แล้ว -> {out_base.resolve()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", default="dataset")
    ap.add_argument("--out_dir", default="dataset_resized")
    ap.add_argument("--width", type=int, default=TARGET_W)
    ap.add_argument("--height", type=int, default=TARGET_H)
    args = ap.parse_args()
    resize_dataset(args.in_dir, args.out_dir, args.width, args.height)


if __name__ == "__main__":
    main()
