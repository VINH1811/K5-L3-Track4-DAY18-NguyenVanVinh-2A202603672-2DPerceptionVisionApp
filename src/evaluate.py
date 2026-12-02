"""Bước 4 · Chọn cấu hình và ngưỡng trên VAL, rồi đo MỘT lần trên TEST (nhãn viết tay của nhóm).

    python src/evaluate.py --split val     # điểm "đeo balo" của 5 phương án, chọn ngưỡng F1 lớn nhất cho từng phương án
    python src/evaluate.py --split test    # đo test với ngưỡng đã chốt; ghi docs/test-metrics.txt, ảnh lỗi đã làm mờ

Đơn vị đo là NGƯỜI: mỗi người một ảnh (ảnh rõ nhất trong số ảnh nhóm đã xem khi viết câu mô tả).
Phương án (cùng tập người, cùng tiêu chí chọn ngưỡng, đo một lượt trên cùng test):
  balo_det      YOLO26n phát hiện balo trên ảnh người      (models/balo_det.pt)
  det_v1        YOLO26n 2 lớp trên cả khung hình, lớp balo (models/final.pt)
  cls           YOLO26n-cls co_balo / khong_balo            (models/balo_cls.pt)
  clip_probe    lớp tuyến tính trên đặc trưng CLIP ViT-B/32 (models/balo_clip_probe.pt)
  world_zs      YOLO-World zero-shot, prompt "backpack"     <- F1 val cao nhất -> phương án chính của app
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from attributes import COLOR_VI, balo_prob, balo_score_on_crop, blur_heads, on_canvas, pose_people, upper_color
from train_clip_probe import ClipProbe

ROOT = Path(__file__).resolve().parents[1]
METHODS = ["balo_det", "det_v1", "cls", "clip_probe", "world_zs"]
MAIN = "world_zs"          # chọn trên VAL: F1 cao nhất (0.643), xem docs/val-metrics.txt


def prf(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    tp, fp = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum())
    fn, tn = int(((pred == 0) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return dict(precision=p, recall=r, f1=f, accuracy=float((pred == y).mean()), tp=tp, fp=fp, fn=fn, tn=tn)


def best_threshold(y, scores):
    grid = np.round(np.arange(0.02, 0.96, 0.01), 2)
    return max((prf(y, (scores >= t).astype(int))["f1"], -t, t) for t in grid)[2]


def load_models():
    world = YOLO(str(ROOT / "models/pretrained/yolov8s-worldv2.pt"))
    world.set_classes(["backpack"])
    return {"balo_det": YOLO(str(ROOT / "models/balo_det.pt")), "det_v1": YOLO(str(ROOT / "models/final.pt")),
            "cls": YOLO(str(ROOT / "models/balo_cls.pt")), "clip_probe": ClipProbe(), "world_zs": world,
            "pose": YOLO(str(ROOT / "models/pretrained/yolo26n-pose.pt"))}


def score_all(rows, split, M):
    out = []
    for r in rows:
        crop = cv2.imread(str(ROOT / "dataset/attr_crops" / split / r["anh"]))
        canvas, (x0, y0, w, h) = on_canvas(crop)
        poses = pose_people(M["pose"], canvas)
        best = max(poses, key=lambda p: (p[0][2] - p[0][0]) * (p[0][3] - p[0][1]), default=None)
        color, used_kp = upper_color(canvas, (best[1], best[2]) if best else None, (x0, y0, x0 + w, y0 + h))
        out.append({**r, "balo_det": balo_score_on_crop(M["balo_det"], crop, 0),
                    "det_v1": balo_score_on_crop(M["det_v1"], crop, 1),
                    "cls": balo_prob(M["cls"], crop), "clip_probe": M["clip_probe"](crop),
                    "world_zs": balo_score_on_crop(M["world_zs"], crop, 0),
                    "mau_du_doan": color, "kp": int(used_kp)})
    return out


def save_error(r, kind, split, pose, idx):
    crop = cv2.imread(str(ROOT / "dataset/attr_crops" / split / r["anh"]))
    h, w = crop.shape[:2]
    safe = blur_heads(crop, [(0, 0, w, h)], pose_people(pose, crop))
    safe = cv2.resize(safe, (max(1, int(w * 240 / h)), 240))
    path = ROOT / "docs/errors" / f"{idx:02d}_{kind}_nguoi{r['nguoi']}.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), safe)
    return path.relative_to(ROOT).as_posix()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], required=True)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(ROOT / f"dataset/attr_{a.split}.csv", encoding="utf-8")))
    M = load_models()
    scored = score_all(rows, a.split, M)
    y = np.array([int(r["co_balo"]) for r in scored])
    S = {m: np.array([r[m] for r in scored]) for m in METHODS}
    thr_file = ROOT / "models/thresholds.json"
    if a.split == "val":
        thr = {m: float(best_threshold(y, S[m])) for m in METHODS}
        thr_file.write_text(json.dumps(thr, indent=1))
        (ROOT / "models/conf.txt").write_text(f"{thr[MAIN]}\n")          # ngưỡng app dùng
    else:
        thr = json.loads(thr_file.read_text())
    M_ = {m: prf(y, (S[m] >= thr[m]).astype(int)) for m in METHODS}
    col = [r for r in scored if r["mau_ao"]]
    col_acc = float(np.mean([r["mau_ao"] == r["mau_du_doan"] for r in col])) if col else 0.0

    lines = []
    if a.split == "test":
        m = M_[MAIN]
        lines.append(f"Kết quả test: Recall đeo balo = {m['recall']:.3f} (precision = {m['precision']:.3f}, "
                     f"F1 = {m['f1']:.3f}, ngưỡng {thr[MAIN]} chọn trên val)")
    lines += [f"Tập: {a.split} · {len(scored)} người (nhãn viết tay của nhóm) · {int(y.sum())} người đeo balo",
              "Ngưỡng (F1 lớn nhất trên val): " + " · ".join(f"{m}={thr[m]}" for m in METHODS), "",
              f"{'phương án':12s} {'precision':>9s} {'recall':>7s} {'f1':>6s} {'accuracy':>8s}   TP  FP  FN  TN"]
    for meth in METHODS:
        m = M_[meth]
        lines.append(f"{meth:12s} {m['precision']:9.3f} {m['recall']:7.3f} {m['f1']:6.3f} {m['accuracy']:8.3f}  "
                     f"{m['tp']:3d} {m['fp']:3d} {m['fn']:3d} {m['tn']:3d}")
    lines += ["", f"Màu áo (YOLO26n-pose vai+hông -> vùng thân -> HSV, không train): accuracy = {col_acc:.3f} "
                  f"trên {len(col)} người có nhãn màu; tỉ lệ đủ keypoint thân = {np.mean([r['kp'] for r in scored]):.3f}"]
    text = "\n".join(lines)
    print(text)
    (ROOT / f"docs/{a.split}-metrics.txt").write_text(text + "\n", encoding="utf-8")
    with open(ROOT / f"docs/{a.split}-predictions.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["nguoi", "camera", "anh", "co_balo", *METHODS, "mau_ao", "mau_du_doan", "kp"],
                           extrasaction="ignore")
        w.writeheader()
        for r in scored:
            w.writerow({**r, **{m: round(r[m], 4) for m in METHODS}})

    if a.split == "test":
        t = thr[MAIN]
        fn = sorted([r for r in scored if int(r["co_balo"]) == 1 and r[MAIN] < t], key=lambda r: r[MAIN])
        fp = sorted([r for r in scored if int(r["co_balo"]) == 0 and r[MAIN] >= t], key=lambda r: -r[MAIN])
        cw = [r for r in col if r["mau_ao"] != r["mau_du_doan"]]
        picks = [("bo_sot_balo", r) for r in fn[:4]] + [("bao_nham_balo", r) for r in fp[:3]] + [("sai_mau_ao", r) for r in cw[:2]]
        errs = [{"loai": k, "nguoi": r["nguoi"], "diem_balo": round(r[MAIN], 3), "nhan_balo": int(r["co_balo"]),
                 "mau_nhan": COLOR_VI.get(r["mau_ao"], ""), "mau_du_doan": COLOR_VI.get(r["mau_du_doan"], ""),
                 "anh": save_error(r, k, a.split, M["pose"], i)} for i, (k, r) in enumerate(picks)]
        (ROOT / "docs/errors.json").write_text(json.dumps(errs, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"Đã lưu {len(errs)} ảnh lỗi (đã làm mờ đầu) vào docs/errors/ · FN={len(fn)} FP={len(fp)}")


if __name__ == "__main__":
    main()
