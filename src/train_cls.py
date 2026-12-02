"""Bước 3c · Fine-tune YOLO26n-cls: ảnh người -> co_balo / khong_balo (nhãn viết tay của nhóm).

    python src/train_cls.py
Ultralytics giữ best.pt theo top-1 trên VAL. Script chép:
  best.pt      -> models/balo_cls.pt
  results.csv  -> docs/train-log-cls.csv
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
    ap.add_argument("--model", default="yolo26n-cls.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    model = YOLO(str(ROOT / "models/pretrained" / a.model) if (ROOT / "models/pretrained" / a.model).exists() else a.model)
    model.train(data=str(ROOT / "dataset/cls"), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
                seed=0, deterministic=True, workers=0, patience=15,
                project=str(ROOT / "runs"), name="yolo26n_cls_balo", exist_ok=True,
                fliplr=0.5, flipud=0.0)
    save_dir = Path(model.trainer.save_dir)
    shutil.copy(save_dir / "weights/best.pt", ROOT / "models/balo_cls.pt")
    shutil.copy(save_dir / "results.csv", ROOT / "docs/train-log-cls.csv")
    (ROOT / "docs/train-config-cls.txt").write_text(
        f"model={a.model} data=dataset/cls epochs={a.epochs} imgsz={a.imgsz} batch={a.batch} device={a.device} "
        f"seed=0 patience=15 fliplr=0.5\nrun_dir={save_dir.relative_to(ROOT)}\n")
    print("Đã chép best.pt -> models/balo_cls.pt, results.csv -> docs/train-log-cls.csv")


if __name__ == "__main__":
    main()
