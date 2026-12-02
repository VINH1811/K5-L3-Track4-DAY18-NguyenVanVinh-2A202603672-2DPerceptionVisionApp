"""Bước 3b · Tập phân loại "co_balo / khong_balo" trên ảnh người, nhãn lấy từ câu VIẾT TAY của nhóm.

Lý do có bước này: nhãn nháp balo từ YOLO26x bỏ sót phần lớn balo (56 box balo / 1.541 người ở train),
nên detector học theo cũng bỏ sót (F1 balo trên val = 0,18). Câu viết tay của nhóm cho nhãn balo theo từng người.

Chia theo địa điểm, giống mọi bước khác:
  train = Sân trường + Sân canteen Lemon   (mọi ảnh nhóm đã xem của mỗi người)
  val   = Đường giảng viên + Sảnh giảng đường 2
  test  = Sảnh giảng đường 1 -> KHÔNG đưa vào đây; chỉ dùng ở src/evaluate.py --split test

    python src/build_cls_dataset.py --project /duong/dan/P-065/mvp
Ra: dataset/cls/{train,val}/{co_balo,khong_balo}/*.jpg (ảnh người thật, KHÔNG commit)
    dataset/cls_counts.json (commit được)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
from pathlib import Path

from build_attr_sets import BALO

ROOT = Path(__file__).resolve().parents[1]
SPLIT = {"Sân trường": "train", "Sân canteen Lemon": "train",
         "Đường giảng viên": "val", "Sảnh giảng đường 2": "val"}      # Sảnh giảng đường 1 = test, bỏ qua


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    a = ap.parse_args()
    proj = Path(a.project)
    db = sqlite3.connect(proj / "data/index.db")
    camera = {tid: cam for tid, cam in db.execute("select id, camera from tracks")}
    people: dict[int, dict] = {}
    for f in ("train", "chinh", "kiem_tra"):
        for line in open(proj / "huan_luyen/du_lieu/nhan_nhom" / f"{f}.jsonl", encoding="utf-8"):
            r = json.loads(line)
            p = people.setdefault(r["nguoi"], {"cau": [], "anh": set()})
            p["cau"].append(r["cau"].lower())
            p["anh"].add(r["anh"])
    out = ROOT / "dataset/cls"
    if out.exists():
        shutil.rmtree(out)
    counts = {}
    for pid, p in people.items():
        split = SPLIT.get(camera.get(pid))
        if split is None:
            continue
        label = "co_balo" if BALO.search(" | ".join(p["cau"])) else "khong_balo"
        d = out / split / label
        d.mkdir(parents=True, exist_ok=True)
        for name in p["anh"]:
            src = proj / "data/crops" / name
            if src.exists():
                shutil.copy(src, d / f"p{pid}_{name}")
                counts.setdefault(split, {}).setdefault(label, {"nguoi": set(), "anh": 0})
                counts[split][label]["nguoi"].add(pid)
                counts[split][label]["anh"] += 1
    summary = {s: {l: {"nguoi": len(v["nguoi"]), "anh": v["anh"]} for l, v in d.items()} for s, d in counts.items()}
    (ROOT / "dataset/cls_counts.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
