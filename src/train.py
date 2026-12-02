"""Bước 2 · Fine-tune YOLO26n (detection 2 lớp: nguoi, balo) trên dataset camera trường.

    python src/train.py                 # GPU nếu có, không thì CPU
    python src/train.py --device cpu --epochs 10 --imgsz 320   # cấu hình nhẹ cho máy yếu

Ultralytics tự giữ best.pt theo mAP trên VAL (không nhìn test). Script chép:
  best.pt      -> models/final.pt
  results.csv  -> docs/train-log.csv
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models/pretrained/yolo26n.pt"))
    ap.add_argument("--data", default=str(ROOT / "dataset/data.yaml"))
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--name", default="yolo26n_nguoi_balo")
    ap.add_argument("--out-weights", default="models/final.pt")
    ap.add_argument("--out-log", default="docs/train-log.csv")
    ap.add_argument("--out-config", default="docs/train-config.txt")
    a = ap.parse_args()

    model = YOLO(a.model)
    model.train(
        data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
        seed=0, deterministic=True, workers=0, patience=25,
        project=str(ROOT / "runs"), name=a.name, exist_ok=True,
        # augmentation: ảnh camera cố định, người nhỏ -> giữ mosaic, lật ngang; không lật dọc
        fliplr=0.5, flipud=0.0, mosaic=1.0, close_mosaic=10,
    )
    save_dir = Path(model.trainer.save_dir)
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "docs").mkdir(exist_ok=True)
    shutil.copy(save_dir / "weights/best.pt", ROOT / a.out_weights)
    shutil.copy(save_dir / "results.csv", ROOT / a.out_log)
    (ROOT / a.out_config).write_text(
        f"model={Path(a.model).name} data={Path(a.data).resolve().relative_to(ROOT)} epochs={a.epochs} imgsz={a.imgsz} batch={a.batch} "
        f"device={a.device} seed=0 patience=25 fliplr=0.5 mosaic=1.0 close_mosaic=10\n"
        f"run_dir={save_dir.relative_to(ROOT)}\n")
    print(f"Đã chép best.pt -> {a.out_weights}, results.csv -> {a.out_log}")


if __name__ == "__main__":
    main()
