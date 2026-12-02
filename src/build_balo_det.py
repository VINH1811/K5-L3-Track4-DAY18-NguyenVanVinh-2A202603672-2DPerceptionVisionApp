"""Bước 3e · Dataset detection "balo" trên ẢNH NGƯỜI (mỗi ảnh người đặt trên nền xám 640x640, đúng tỉ lệ gốc).

Nhãn = nhãn viết tay của nhóm (có / không balo) + vị trí box nháp từ YOLO-World (prompt "backpack"):
  - người nhãn tay "co_balo"   : giữ box YOLO-World tốt nhất nếu conf >= 0.25, tâm ở phần giữa người
                                 (|lệch ngang| <= 35% bề rộng) và cao >= 12% chiều cao người
                                 không có box như vậy -> bỏ ảnh (balo bị khuất khi người quay mặt về camera,
                                 hoặc box rơi vào người đứng cạnh)
  - người nhãn tay "khong_balo": ảnh âm (file nhãn rỗng); nếu YOLO-World rất chắc có balo (>= 0.5)
                                 -> bỏ ảnh vì nhãn tay có thể bỏ sót
  - train: lấy ngẫu nhiên (seed 0) số ảnh âm = 2 x ảnh dương để cân bằng; val giữ nguyên tỉ lệ thật
Chỉ dùng địa điểm train và val (dataset/cls/). Địa điểm test không có ở đây.

    python src/build_balo_det.py
Ra: dataset_balo/images/{train,val}/*.jpg (KHÔNG commit), dataset_balo/labels/... (commit), dataset_balo/data.yaml
"""
from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

import cv2
from ultralytics import YOLO

from attributes import on_canvas

ROOT = Path(__file__).resolve().parents[1]
MIN_POS_CONF = 0.25
NEG_PER_POS = 2          # train: giữ số ảnh âm = 2 x số ảnh dương (trước đó 16:1 -> model chỉ học "không có balo")


def main():
    world = YOLO(str(ROOT / "models/pretrained/yolov8s-worldv2.pt"))
    world.set_classes(["backpack"])
    out = ROOT / "dataset_balo"
    if out.exists():
        shutil.rmtree(out)
    stats = {}
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)
        st = {"duong": 0, "am": 0, "bo_khong_box": 0, "bo_nghi_ngo": 0}
        for label in ("co_balo", "khong_balo"):
            for p in sorted((ROOT / "dataset/cls" / split / label).glob("*.jpg")):
                canvas, (x0, y0, w, h) = on_canvas(cv2.imread(str(p)))
                r = world.predict(canvas, imgsz=640, conf=0.05, verbose=False)[0]
                inside = [(c, b) for c, b in zip(r.boxes.conf.tolist(), r.boxes.xywhn.tolist())
                          if x0 <= b[0] * 640 <= x0 + w and y0 <= b[1] * 640 <= y0 + h]
                if label == "co_balo":
                    # chỉ giữ box đủ chắc, nằm ở phần giữa người (không phải người đứng cạnh) và đủ lớn;
                    # loại ảnh balo bị khuất (người quay mặt về camera) dù câu mô tả có ghi "balo"
                    inside = [(c, b) for c, b in inside if c >= MIN_POS_CONF
                              and abs(b[0] * 640 - (x0 + w / 2)) <= 0.35 * w and b[3] * 640 >= 0.12 * h]
                    if not inside:
                        st["bo_khong_box"] += 1
                        continue
                    lines = [f"0 {b[0]:.6f} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f}" for _, b in [max(inside)]]
                    st["duong"] += 1
                else:
                    if any(c >= 0.5 for c, _ in inside):
                        st["bo_nghi_ngo"] += 1
                        continue
                    lines = []
                    st["am"] += 1
                cv2.imwrite(str(out / "images" / split / p.name), canvas)
                (out / "labels" / split / f"{p.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        if split == "train":
            neg = sorted(f for f in (out / "labels" / split).glob("*.txt") if f.stat().st_size == 0)
            keep = set(random.Random(0).sample(neg, min(len(neg), NEG_PER_POS * st["duong"])))
            for f in neg:
                if f not in keep:
                    f.unlink()
                    (out / "images" / split / f"{f.stem}.jpg").unlink()
            st["am_bo_de_can_bang"] = len(neg) - len(keep)
            st["am"] = len(keep)
        stats[split] = st
        print(split, st)
    (out / "data.yaml").write_text("train: images/train\nval: images/val\nnames: {0: balo}\n")
    (out / "stats.json").write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
