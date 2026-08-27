"""
crop_wing.py — ตัด (crop) เฉพาะบริเวณปีกออกจากพื้นหลัง (crop-only, ไม่ลบพื้นหลัง)
=================================================================================
สำหรับภาพปีก Culicoides พื้นหลังอ่อน ปีกโปร่งแสงวางเด่นกลางเฟรม
รองรับภาพขนาดต่างกันมาก (ทดสอบทั้ง 491px และ 4912px)

วิธี (classical CV, ไม่ต้องเทรน):
  edge(Sobel+Otsu) -> ลบฝุ่นเล็ก(open) -> adaptive dilation เชื่อม edge ปีก
  -> เลือก component ที่คลุมจุดกึ่งกลางเฟรม + ใหญ่สุด (กันไปจับฝุ่น)
  -> ถ้า coverage เกิน cap (ฝุ่นเชื่อมกันทั้งเฟรม) ลด dilation อัตโนมัติ
  -> bbox + padding แล้ว crop

*** ทำแค่ crop ไม่ mask พื้นหลัง *** เพราะขอบปีกจางคือจุดที่ segment พลาดบ่อย
    ถ้า mask ผิดจะลบลาย spot (ฟีเจอร์วินิจฉัย) ทิ้ง — เสี่ยงเกินได้ไม่คุ้ม

การใช้งาน
  python crop_wing.py --in_dir raw_dataset --out_dir cropped_dataset
  # ตรวจ overlay ในโฟลเดอร์ _qc, กรอง crop_log.csv คอลัมน์ flag
  # แก้ x,y,w,h ที่พลาดใน crop_log.csv แล้วรันซ้ำ:
  python crop_wing.py --in_dir raw_dataset --out_dir cropped_dataset --apply_overrides crop_log.csv
"""
import argparse, csv, os
from pathlib import Path
import cv2, numpy as np

EXTS = {".tif", ".tiff", ".jpg", ".jpeg", ".png"}


def detect_wing(img_bgr, work_max=1000, cov_cap=0.55):
    H, W = img_bgr.shape[:2]
    scale = min(1.0, work_max / max(H, W))
    small = (cv2.resize(img_bgr, (int(W*scale), int(H*scale)),
                        interpolation=cv2.INTER_AREA) if scale < 1 else img_bgr)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    sh, sw = gray.shape
    cx, cy = sw/2.0, sh/2.0

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.normalize(cv2.magnitude(gx, gy), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, edges = cv2.threshold(cv2.GaussianBlur(mag, (3,3), 0), 0, 255,
                             cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    edges = cv2.morphologyEx(edges, cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3)), iterations=1)

    best = None
    for frac in [0.035, 0.028, 0.02, 0.014, 0.01]:
        d = max(3, int(min(sh, sw)*frac) | 1)
        kd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))
        blob = cv2.morphologyEx(cv2.dilate(edges, kd, iterations=1),
                                cv2.MORPH_CLOSE, kd, iterations=1)
        cnts, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        central = [c for c in cnts if cv2.pointPolygonTest(c, (cx, cy), False) >= 0]
        pool = central if central else cnts
        c = max(pool, key=cv2.contourArea)
        m = np.zeros_like(gray); cv2.drawContours(m, [c], -1, 255, cv2.FILLED)
        m = cv2.erode(m, kd, iterations=1)
        cc, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cc:
            continue
        c = max(cc, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        cov = (w*h)/float(sw*sh)
        if best is None:
            best = (x, y, w, h, cov)
        if cov <= cov_cap:
            best = (x, y, w, h, cov); break

    if best is None:
        return None
    x, y, w, h, cov = best
    inv = 1.0/scale
    return int(x*inv), int(y*inv), int(w*inv), int(h*inv), cov


def apply_pad(x, y, w, h, W, H, pad_frac):
    pad = int(max(w, h)*pad_frac)
    return max(0, x-pad), max(0, y-pad), min(W, x+w+pad), min(H, y+h+pad)


def qc_flag(cov, x, y, w, h, W, H):
    r = []
    if cov < 0.02: r.append("too_small")
    if cov > 0.55: r.append("too_large")
    m = max(2, int(min(W, H)*0.01))
    if x <= m or y <= m or x+w >= W-m or y+h >= H-m: r.append("touches_edge")
    return ";".join(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--pad_frac", type=float, default=0.10)
    ap.add_argument("--qc_dir", default="_qc")
    ap.add_argument("--log", default="crop_log.csv")
    ap.add_argument("--apply_overrides", default=None)
    args = ap.parse_args()

    in_base, out_base, qc_base = Path(args.in_dir), Path(args.out_dir), Path(args.qc_dir)
    out_base.mkdir(parents=True, exist_ok=True)

    overrides = {}
    if args.apply_overrides and os.path.exists(args.apply_overrides):
        with open(args.apply_overrides, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    overrides[row["path"]] = tuple(int(float(row[k])) for k in ("x","y","w","h"))
                except (ValueError, KeyError):
                    pass
        print(f"Loaded {len(overrides)} overrides")

    files = sorted(p for p in in_base.rglob("*") if p.suffix.lower() in EXTS)
    rows, n_ok, n_flag, n_fail = [], 0, 0, 0

    for p in files:
        rel = p.relative_to(in_base); key = str(rel)
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            rows.append({"path":key,"x":"","y":"","w":"","h":"","coverage":"","flag":"read_fail"}); n_fail+=1; continue
        H, W = img.shape[:2]

        if key in overrides:
            x, y, w, h = overrides[key]; cov = (w*h)/float(W*H); flag = "override"
        else:
            det = detect_wing(img)
            if det is None:
                rows.append({"path":key,"x":"","y":"","w":"","h":"","coverage":"","flag":"no_wing_found"}); n_fail+=1; continue
            x, y, w, h, cov = det
            flag = qc_flag(cov, x, y, w, h, W, H)

        x0, y0, x1, y1 = apply_pad(x, y, w, h, W, H, args.pad_frac)
        out_path = out_base/rel.with_suffix(".png"); out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), img[y0:y1, x0:x1])

        qc_path = qc_base/rel.with_suffix(".png"); qc_path.parent.mkdir(parents=True, exist_ok=True)
        vis = img.copy()
        color = (0,0,255) if flag and flag != "override" else (0,180,0)
        cv2.rectangle(vis, (x0,y0), (x1,y1), color, max(2, W//350))
        cv2.imwrite(str(qc_path), vis)

        rows.append({"path":key,"x":x,"y":y,"w":w,"h":h,"coverage":f"{cov:.3f}","flag":flag})
        if flag and flag != "override": n_flag += 1
        else: n_ok += 1

    with open(args.log, "w", newline="", encoding="utf-8") as f:
        wri = csv.DictWriter(f, fieldnames=["path","x","y","w","h","coverage","flag"])
        wri.writeheader(); wri.writerows(rows)

    print(f"\nเสร็จ: total={len(files)}  ok={n_ok}  ต้องตรวจ(flag)={n_flag}  fail={n_fail}")
    print(f"- ภาพ crop: {out_base}/")
    print(f"- overlay ตรวจตา: {qc_base}/ (กรอบแดง=ควรตรวจ, เขียว=ผ่าน auto)")
    print(f"- log: {args.log} (กรอง flag != '' เพื่อดูรูปที่ต้องแก้)")


if __name__ == "__main__":
    main()
