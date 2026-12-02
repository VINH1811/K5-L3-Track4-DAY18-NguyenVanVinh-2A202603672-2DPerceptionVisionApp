"""App · Lọc người theo đặc điểm trong video camera trường.

    python src/app.py --video duong/dan/video.mp4 --balo 1 --ao trang --start 120 --seconds 60

Luồng:
  1. YOLO26n tự train (models/final.pt) phát hiện "nguoi"; ByteTrack gán ID cho từng người.
  2. Mỗi người: cắt ảnh (mở rộng 10%), đặt lên nền xám, YOLO-World (prompt "backpack") chấm điểm balo;
     điểm >= ngưỡng chọn trên val (models/conf.txt) -> frame đó "thấy balo".
     (YOLO-World được chọn vì F1 trên val cao nhất trong 5 phương án, xem docs/val-metrics.txt.)
  3. YOLO26n-pose: vai + hông -> vùng thân áo -> màu áo; mũi/mắt/tai -> làm mờ đầu khi xuất ảnh.
  4. Gộp theo ID: một người chỉ được tính khi thấy ở >= MIN_FRAMES frame; balo = tỉ lệ frame thấy balo >= 0.3;
     màu áo = màu xuất hiện nhiều nhất. Nhờ vậy kết quả không "chớp" theo từng frame.
  5. Lọc theo truy vấn (--balo, --ao), in danh sách người khớp + thời điểm, ghi báo cáo HTML,
     ảnh người khớp (đã làm mờ đầu) và video có box (đã làm mờ đầu).
"""
from __future__ import annotations

import argparse
import html
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import imageio_ffmpeg
from ultralytics import YOLO

from attributes import COLOR_VI, balo_score_on_crop, blur_heads, match_pose, pose_people, upper_color

ROOT = Path(__file__).resolve().parents[1]
MIN_FRAMES = 3
BALO_RATIO = 0.3


def fmt_t(sec: float) -> str:
    return f"{int(sec // 60):02d}:{int(sec % 60):02d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--balo", type=int, choices=[0, 1], default=None, help="1: chỉ người đeo balo, 0: không đeo")
    ap.add_argument("--ao", choices=sorted(COLOR_VI), default=None, help="màu áo cần tìm")
    ap.add_argument("--start", type=float, default=0.0, help="giây bắt đầu")
    ap.add_argument("--seconds", type=float, default=60.0, help="độ dài đoạn xử lý")
    ap.add_argument("--stride", type=int, default=3, help="xử lý 1 trên N frame")
    ap.add_argument("--out", default=str(ROOT / "docs/demo"))
    ap.add_argument("--weights", default=str(ROOT / "models/final.pt"))
    a = ap.parse_args()

    conf_balo = float((ROOT / "models/conf.txt").read_text().strip())
    det = YOLO(a.weights)
    world = YOLO(str(ROOT / "models/pretrained/yolov8s-worldv2.pt"))
    world.set_classes(["backpack"])
    pose = YOLO(str(ROOT / "models/pretrained/yolo26n-pose.pt"))
    out = Path(a.out)
    (out / "nguoi").mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.set(cv2.CAP_PROP_POS_MSEC, a.start * 1000)
    n_total = int(a.seconds * fps)
    W, H = int(cap.get(3)), int(cap.get(4))
    writer = cv2.VideoWriter(str(out / "demo_tmp.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps / a.stride, (W, H))

    tracks = defaultdict(lambda: {"frames": 0, "balo": 0, "colors": Counter(), "t0": None, "t1": None,
                                  "best_area": 0, "thumb": None})
    for i in range(n_total):
        ok, frame = cap.read()
        if not ok:
            break
        if i % a.stride:
            continue
        t = a.start + i / fps
        r = det.track(frame, persist=True, conf=0.25, classes=[0], tracker="bytetrack.yaml", verbose=False)[0]
        boxes, cls = r.boxes.xyxy.tolist(), r.boxes.cls.int().tolist()
        ids = r.boxes.id.int().tolist() if r.boxes.id is not None else [None] * len(boxes)
        people = [(b, tid) for b, c, tid in zip(boxes, cls, ids) if c == 0 and tid is not None]
        owners = set()
        for k, (b, _) in enumerate(people):
            x1, y1, x2, y2 = b
            mx, my = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
            crop = frame[max(0, int(y1 - my)):int(y2 + my), max(0, int(x1 - mx)):int(x2 + mx)]
            if crop.size and balo_score_on_crop(world, crop, 0) >= conf_balo:
                owners.add(k)
        poses = pose_people(pose, frame)
        safe = blur_heads(frame, [b for b, c in zip(boxes, cls) if c == 0], poses)
        # video gốc có chữ ngày giờ + địa chỉ ở góc dưới phải -> làm mờ trước khi xuất
        oy, ox = int(0.74 * H), int(0.72 * W)
        safe[oy:, ox:] = cv2.GaussianBlur(safe[oy:, ox:], (51, 51), 0)
        for k, (b, tid) in enumerate(people):
            tr = tracks[tid]
            tr["frames"] += 1
            tr["balo"] += int(k in owners)
            color, _ = upper_color(frame, match_pose(b, poses), [int(v) for v in b])
            if color:
                tr["colors"][color] += 1
            tr["t0"] = t if tr["t0"] is None else tr["t0"]
            tr["t1"] = t
            x1, y1, x2, y2 = (int(v) for v in b)
            area = (x2 - x1) * (y2 - y1)
            if area > tr["best_area"]:
                tr["best_area"], tr["thumb"] = area, safe[max(0, y1):y2, max(0, x1):x2].copy()
            lab = f"#{tid}" + (" balo" if k in owners else "") + (f" {color}" if color else "")
            col = (0, 140, 255) if k in owners else (0, 200, 0)
            cv2.rectangle(safe, (x1, y1), (x2, y2), col, 2)
            cv2.putText(safe, lab, (x1, max(12, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
        cv2.putText(safe, f"t={fmt_t(t)}  nguoi={len(people)}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        writer.write(safe)
    writer.release()
    # mp4v không phát được trên trình duyệt/GitHub -> chuyển sang H.264
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(out / "demo_tmp.mp4"), 
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "28", str(out / "demo.mp4")], check=True)
    (out / "demo_tmp.mp4").unlink()

    people = []
    for tid, tr in tracks.items():
        if tr["frames"] < MIN_FRAMES:
            continue
        has_balo = int(tr["balo"] / tr["frames"] >= BALO_RATIO)
        color = tr["colors"].most_common(1)[0][0] if tr["colors"] else ""
        people.append({"id": tid, "frames": tr["frames"], "balo": has_balo, "ti_le_balo": round(tr["balo"] / tr["frames"], 2),
                       "mau_ao": color, "tu": fmt_t(tr["t0"]), "den": fmt_t(tr["t1"]), "thumb": tr["thumb"]})
    match = [p for p in people if (a.balo is None or p["balo"] == a.balo) and (a.ao is None or p["mau_ao"] == a.ao)]
    query = " + ".join(x for x in [("đeo balo" if a.balo == 1 else "không balo" if a.balo == 0 else ""),
                                   (f"áo {COLOR_VI[a.ao]}" if a.ao else "")] if x) or "tất cả"

    for p in match:
        if p["thumb"] is not None and p["thumb"].size:
            cv2.imwrite(str(out / "nguoi" / f"nguoi_{p['id']}.jpg"), p["thumb"])
    summary = {"video": Path(a.video).name, "doan": f"{fmt_t(a.start)}–{fmt_t(a.start + a.seconds)}", "truy_van": query,
               "so_nguoi_xac_nhan": len(people), "so_nguoi_deo_balo": sum(p["balo"] for p in people),
               "so_nguoi_khop": len(match), "nguong_balo": conf_balo,
               "khop": [{k: v for k, v in p.items() if k != "thumb"} for p in match]}
    (out / "ket_qua.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    cards = "".join(
        f"<div class=c><img src='nguoi/nguoi_{p['id']}.jpg'><b>Người #{p['id']}</b>"
        f"<span>{p['tu']} → {p['den']}</span><span>{'đeo balo' if p['balo'] else 'không balo'} "
        f"({p['ti_le_balo']:.0%} frame)</span><span>áo {COLOR_VI.get(p['mau_ao'], '?')}</span></div>" for p in match)
    (out / "index.html").write_text(f"""<!doctype html><meta charset=utf-8><title>Kết quả lọc người</title>
<style>body{{font-family:sans-serif;margin:24px}}.g{{display:flex;flex-wrap:wrap;gap:12px}}
.c{{border:1px solid #ccc;border-radius:8px;padding:8px;width:150px;display:flex;flex-direction:column;gap:4px;font-size:13px}}
.c img{{height:180px;object-fit:contain;background:#eee}}</style>
<h2>Lọc người: {html.escape(query)}</h2>
<p>Video {html.escape(summary['video'])} · đoạn {summary['doan']} · {len(people)} người xác nhận (≥ {MIN_FRAMES} frame) ·
{summary['so_nguoi_deo_balo']} người đeo balo · <b>{len(match)} người khớp</b>. Đầu đã được làm mờ.</p>
<video src="demo.mp4" controls style="max-width:100%"></video>
<div class=g>{cards}</div>""", encoding="utf-8")
    print(f"Truy vấn: {query}")
    print(f"{len(people)} người xác nhận · {summary['so_nguoi_deo_balo']} đeo balo · {len(match)} người khớp")
    for p in match:
        print(f"  người #{p['id']:>4}  {p['tu']}–{p['den']}  balo={p['balo']} ({p['ti_le_balo']:.0%})  áo={COLOR_VI.get(p['mau_ao'], '?')}")
    print(f"Báo cáo: {out / 'index.html'} · video: {out / 'demo.mp4'}")


if __name__ == "__main__":
    main()
