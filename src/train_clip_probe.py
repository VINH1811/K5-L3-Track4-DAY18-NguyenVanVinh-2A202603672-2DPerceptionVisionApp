"""Bước 3d · Linear probe trên đặc trưng ảnh CLIP ViT-B/32: ảnh người -> xác suất "đeo balo".

CLIP (bài 06–07) cho mỗi ảnh một vector 512 chiều. Ta GIỮ NGUYÊN CLIP và chỉ TRAIN một lớp tuyến tính
(logistic regression, 513 tham số) trên nhãn viết tay của nhóm ở các địa điểm train. Ít dữ liệu (97 người đeo balo)
nên học một lớp trên đặc trưng sẵn có ổn định hơn train cả mạng.

    python src/train_clip_probe.py              # 25 epoch: chọn trên val (F1 theo người tốt nhất khi quét 25/50/100/200/300)
Ra: models/balo_clip_probe.pt (trọng số lớp tuyến tính), docs/train-log-clip-probe.csv
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import clip
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def load_clip():
    model, preprocess = clip.load("ViT-B/32", device=DEV)
    model.eval()
    return model, preprocess


@torch.no_grad()
def embed(model, preprocess, images: list) -> torch.Tensor:
    """images: list ảnh PIL. Trả (N, 512) đã chuẩn hoá L2."""
    out = []
    for i in range(0, len(images), 64):
        x = torch.stack([preprocess(im) for im in images[i:i + 64]]).to(DEV)
        f = model.encode_image(x).float()
        out.append(f / f.norm(dim=-1, keepdim=True))
    return torch.cat(out).cpu()


def folder(split):
    xs, ys = [], []
    for label, y in (("co_balo", 1), ("khong_balo", 0)):
        for p in sorted((ROOT / "dataset/cls" / split / label).glob("*.jpg")):
            xs.append(Image.open(p).convert("RGB"))
            ys.append(y)
    return xs, torch.tensor(ys, dtype=torch.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    a = ap.parse_args()
    torch.manual_seed(0)
    model, preprocess = load_clip()
    xtr, ytr = folder("train")
    xva, yva = folder("val")
    ftr, fva = embed(model, preprocess, xtr), embed(model, preprocess, xva)
    head = torch.nn.Linear(512, 1)
    pos_weight = torch.tensor([(ytr == 0).sum() / (ytr == 1).sum()])          # bù mất cân bằng lớp
    opt = torch.optim.AdamW(head.parameters(), lr=1e-2, weight_decay=1e-3)
    log = []
    for ep in range(1, a.epochs + 1):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(head(ftr * 10).squeeze(1), ytr, pos_weight=pos_weight)
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % 5 == 0:
            with torch.no_grad():
                pv = torch.sigmoid(head(fva * 10).squeeze(1))
                vloss = torch.nn.functional.binary_cross_entropy(pv, yva).item()
                acc = ((pv >= 0.5).float() == yva).float().mean().item()
            log.append({"epoch": ep, "train_loss": round(loss.item(), 4), "val_loss": round(vloss, 4), "val_acc": round(acc, 4)})
            print(log[-1])
    torch.save({"weight": head.weight.data, "bias": head.bias.data, "scale": 10.0, "clip": "ViT-B/32"},
               ROOT / "models/balo_clip_probe.pt")
    with open(ROOT / "docs/train-log-clip-probe.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(log[0]))
        w.writeheader(); w.writerows(log)
    print(f"train {len(ytr)} ảnh ({int(ytr.sum())} co_balo) · val {len(yva)} ảnh · đã lưu models/balo_clip_probe.pt")


class ClipProbe:
    """Dùng ở evaluate.py và app.py: crop BGR (OpenCV) -> xác suất đeo balo."""

    def __init__(self, path=ROOT / "models/balo_clip_probe.pt"):
        ck = torch.load(path, map_location="cpu")
        self.model, self.preprocess = load_clip()
        self.w, self.b, self.scale = ck["weight"], ck["bias"], ck["scale"]

    def __call__(self, crop_bgr) -> float:
        im = Image.fromarray(crop_bgr[:, :, ::-1].copy())
        f = embed(self.model, self.preprocess, [im])
        return float(torch.sigmoid(f @ self.w.T * self.scale + self.b))


if __name__ == "__main__":
    main()
