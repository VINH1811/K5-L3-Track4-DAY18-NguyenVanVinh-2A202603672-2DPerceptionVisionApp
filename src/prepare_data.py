"""Bước 1 · Tạo dataset detection 2 lớp (nguoi, balo) từ video camera trường của đề tài NCKH.

Việc script làm:
  1. Lấy mẫu frame thưa từ mỗi video (mặc định 1 frame / 15 giây, tối đa 120 ứng viên mỗi video).
  2. Dùng model lớn YOLO26x (COCO) tạo NHÃN NHÁP cho hai lớp: person -> nguoi, backpack -> balo.
  3. Tuyển chọn frame tốt nhất: có ít nhất MIN_PEOPLE người, ưu tiên frame có balo, cách nhau đủ xa.
  4. Chia train / val / test THEO ĐỊA ĐIỂM (mọi frame của một địa điểm nằm chung một tập).
  5. Ghi ảnh + nhãn theo định dạng YOLO và ảnh vẽ nhãn để soát (dataset/review/).

Nhãn nháp KHÔNG phải đáp án: phải soát lại (bắt buộc với test) trước khi train / đo.

    python src/prepare_data.py --videos /duong/dan/web_videos
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
CLASSES = {0: "nguoi", 1: "balo"}
COCO_TO_OURS = {0: 0, 24: 1}          # COCO person -> nguoi, COCO backpack -> balo

# Chia theo địa điểm: không địa điểm nào xuất hiện ở hai tập.
SPLIT_BY_LOCATION = {
    "SanTruong1": "train", "SanTruong2": "train", "SanTruong3": "train",
    "SanCanteenLemon1": "train", "SanCanteenLemon2": "train", "SanCanteenLemon3": "train",
    "DuongGiangVien": "val", "SanhGiangDuongHai": "val",
    "SanhGiangDuongMot": "test",
}
# Số frame giữ lại mỗi video (tập nhỏ, chọn lọc).
KEEP_PER_VIDEO = {"train": 35, "val": 30, "test": 60}
MIN_PEOPLE = 2
MIN_GAP_S = 20                      # hai frame giữ lại của cùng video cách nhau >= 20 giây


def sample_times(cap, every_s: float, max_n: int) -> list[float]:
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    step = max(every_s, dur / max_n)
    t, out = step / 2, []
    while t < dur:
        out.append(t)
        t += step
    return out


def read_at(cap, t: float):
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()
    return frame if ok else None


def draft_labels(teacher, frame, conf: float):
    """Nhãn nháp từ model lớn: list (cls, cx, cy, w, h, score) đã chuẩn hoá 0..1."""
    r = teacher.predict(frame, conf=conf, classes=list(COCO_TO_OURS), imgsz=640, verbose=False)[0]
    out = []
    for c, s, b in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xywhn.tolist()):
        out.append((COCO_TO_OURS[int(c)], *b, s))
    return out


def pick(cands, keep: int):
    """Ưu tiên frame có balo, rồi nhiều người; giữ khoảng cách thời gian tối thiểu."""
    cands = [c for c in cands if sum(l[0] == 0 for l in c["labels"]) >= MIN_PEOPLE]
    cands.sort(key=lambda c: (sum(l[0] == 1 for l in c["labels"]) > 0,
                              sum(l[0] == 0 for l in c["labels"])), reverse=True)
    chosen = []
    for c in cands:
        if all(abs(c["t"] - o["t"]) >= MIN_GAP_S for o in chosen):
            chosen.append(c)
        if len(chosen) == keep:
            break
    return sorted(chosen, key=lambda c: c["t"])


def draw(frame, labels):
    h, w = frame.shape[:2]
    img = frame.copy()
    for cls, cx, cy, bw, bh, *_ in labels:
        x1, y1, x2, y2 = int((cx - bw / 2) * w), int((cy - bh / 2) * h), int((cx + bw / 2) * w), int((cy + bh / 2) * h)
        color = (0, 200, 0) if cls == 0 else (0, 140, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, CLASSES[cls], (x1, max(12, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True, help="thư mục chứa 9 video .mp4 của đề tài")
    ap.add_argument("--out", default=str(ROOT / "dataset"))
    ap.add_argument("--teacher", default=str(ROOT / "models/pretrained/yolo26x.pt"))
    ap.add_argument("--every", type=float, default=15.0)
    ap.add_argument("--max-cands", type=int, default=120)
    ap.add_argument("--conf", type=float, default=0.35)
    a = ap.parse_args()
    random.seed(0)
    out = Path(a.out)
    teacher = YOLO(a.teacher)
    manifest = []
    for video in sorted(Path(a.videos).glob("*.mp4")):
        name = video.stem
        split = SPLIT_BY_LOCATION.get(name)
        if split is None:
            print("bỏ qua", name)
            continue
        cap = cv2.VideoCapture(str(video))
        cands = []
        for t in sample_times(cap, a.every, a.max_cands):
            frame = read_at(cap, t)
            if frame is not None:
                cands.append({"t": t, "frame": frame, "labels": draft_labels(teacher, frame, a.conf)})
        chosen = pick(cands, KEEP_PER_VIDEO[split])
        for d in ("images", "labels", "review"):
            (out / d / split).mkdir(parents=True, exist_ok=True)
        for c in chosen:
            stem = f"{name}_{int(c['t']):05d}"
            cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), c["frame"])
            with open(out / "labels" / split / f"{stem}.txt", "w") as f:
                for cls, cx, cy, bw, bh, _ in c["labels"]:
                    f.write(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
            cv2.imwrite(str(out / "review" / split / f"{stem}.jpg"), draw(c["frame"], c["labels"]))
            manifest.append({"file": f"{stem}.jpg", "video": name, "split": split, "t_s": round(c["t"], 1),
                             "nguoi": sum(l[0] == 0 for l in c["labels"]), "balo": sum(l[0] == 1 for l in c["labels"])})
        print(f"{name:20s} {split:5s} ứng viên {len(cands):3d} → giữ {len(chosen):2d}", flush=True)
    (out / "data.yaml").write_text(
        "# không ghi path: Ultralytics lấy thư mục chứa file này làm gốc\ntrain: images/train\nval: images/val\ntest: images/test\nnames: {0: nguoi, 1: balo}\n")
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    for s in ("train", "val", "test"):
        rows = [m for m in manifest if m["split"] == s]
        print(f"{s:5s}: {len(rows):3d} ảnh · {sum(m['nguoi'] for m in rows):4d} người · {sum(m['balo'] for m in rows):3d} balo")


if __name__ == "__main__":
    main()
