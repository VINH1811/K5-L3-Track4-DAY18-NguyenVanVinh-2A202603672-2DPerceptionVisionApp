"""Bước 3 · Tập đánh giá thuộc tính từ NHÃN VIẾT TAY của nhóm NCKH (không dùng nhãn nháp của model).

Mỗi người (track) được nhóm viết một hoặc nhiều câu mô tả, kèm tên ảnh cắt người họ đã xem. Từ câu mô tả,
script trích hai thuộc tính:
  co_balo : câu có nhắc "balo" / "ba lô" / "đeo cặp"            -> 1, ngược lại 0
  mau_ao  : màu của áo thân trên (đen, trắng, xám, đỏ, xanh, vàng/nâu) nếu câu ghi rõ, ngược lại để trống

Chia theo ĐỊA ĐIỂM, cùng cách chia với dataset detection:
  val  = Đường giảng viên + Sảnh giảng đường 2  -> dùng để CHỌN ngưỡng
  test = Sảnh giảng đường 1                      -> đo MỘT lần sau khi chốt

    python src/build_attr_sets.py --project /duong/dan/P-065/mvp
Ra: dataset/attr_val.csv, dataset/attr_test.csv (commit được: chỉ có mã người, tên ảnh, nhãn)
    dataset/attr_crops/<split>/*.jpg (ảnh người thật, KHÔNG commit)
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLIT_BY_CAMERA = {"Đường giảng viên": "val", "Sảnh giảng đường 2": "val", "Sảnh giảng đường 1": "test"}

# Nhóm màu dùng chung cho nhãn và cho app (gộp các màu gần nhau để nhãn tay và ước lượng ổn định hơn)
COLOR_WORDS = [
    ("trắng", "trang"), ("đen", "den"), ("xám", "xam"), ("ghi", "xam"), ("bạc", "xam"),
    ("đỏ", "do"), ("hồng", "do"), ("đô", "do"), ("mận", "do"),
    ("xanh", "xanh"), ("tím", "xanh"),
    ("vàng", "vang_nau"), ("cam", "vang_nau"), ("nâu", "vang_nau"), ("be", "vang_nau"), ("kem", "vang_nau"),
]
BALO = re.compile(r"\b(balo|ba lô|ba-lô|đeo cặp|cặp sách|đelo balo)\b")
UPPER = re.compile(r"\báo(?! mưa)\b([^,;.]*)")   # "áo ..." đến dấu phẩy đầu tiên


def upper_color(text: str) -> str:
    for m in UPPER.finditer(text):
        seg = m.group(1)
        hits = [(seg.find(w), g) for w, g in COLOR_WORDS if re.search(rf"\b{w}\b", seg)]
        if hits:
            return min(hits)[1]
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True, help="thư mục mvp/ của đề tài (chứa data/ và huan_luyen/du_lieu/)")
    a = ap.parse_args()
    proj = Path(a.project)
    db = sqlite3.connect(proj / "data/index.db")
    camera = {tid: cam for tid, cam in db.execute("select id, camera from tracks")}
    quality = {p: q for p, q in db.execute("select crop_path, quality from keyframes")}
    labels_dir = proj / "huan_luyen/du_lieu/nhan_nhom"
    people: dict[int, dict] = {}
    for f in ("train", "chinh", "kiem_tra"):
        for line in open(labels_dir / f"{f}.jsonl", encoding="utf-8"):
            r = json.loads(line)
            p = people.setdefault(r["nguoi"], {"cau": [], "anh": set()})
            p["cau"].append(r["cau"].lower())
            p["anh"].add(r["anh"])
    out_rows = {"val": [], "test": []}
    for pid, p in sorted(people.items()):
        split = SPLIT_BY_CAMERA.get(camera.get(pid))
        if split is None:
            continue
        text = " | ".join(p["cau"])
        crop = max(p["anh"], key=lambda n: quality.get(n, 0))      # ảnh rõ nhất trong số ảnh nhóm đã xem
        src = proj / "data/crops" / crop
        if not src.exists():
            continue
        dst = ROOT / "dataset/attr_crops" / split / crop
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, dst)
        out_rows[split].append({"nguoi": pid, "camera": camera[pid], "anh": crop,
                                "co_balo": int(bool(BALO.search(text))), "mau_ao": upper_color(text)})
    for split, rows in out_rows.items():
        with open(ROOT / f"dataset/attr_{split}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, ["nguoi", "camera", "anh", "co_balo", "mau_ao"])
            w.writeheader()
            w.writerows(rows)
        n_col = sum(1 for r in rows if r["mau_ao"])
        print(f"{split:4s}: {len(rows)} người · đeo balo {sum(r['co_balo'] for r in rows)} · có nhãn màu áo {n_col}")


if __name__ == "__main__":
    main()
