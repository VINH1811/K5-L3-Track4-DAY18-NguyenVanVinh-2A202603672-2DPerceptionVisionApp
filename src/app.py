"""App · Lọc người theo đặc điểm trong video camera trường.

    python src/app.py --video duong/dan/video.mp4 --balo 1 --ao den --start 300 --seconds 60

Luồng:
  1. YOLO26n tự train (models/final.pt) phát hiện "nguoi"; ByteTrack (src/tracker.yaml) gán ID cho từng người.
  2. Mỗi người: cắt ảnh (mở rộng 10%), đặt lên nền xám, YOLO-World (prompt "backpack") chấm điểm balo;
     điểm >= ngưỡng chọn trên val (models/conf.txt) -> frame đó "thấy balo".
     (YOLO-World được chọn vì F1 trên val cao nhất trong 5 phương án, xem docs/val-metrics.txt.)
  3. YOLO26n-pose: vai + hông -> vùng thân áo -> màu áo; mũi/mắt/tai -> làm mờ đầu khi xuất ảnh;
     mắt cá chân + vai + đầu -> biết frame nào thấy TRỌN người để cắt ảnh.
  4. Gộp theo ID: một người chỉ được tính khi thấy ở >= MIN_FRAMES frame; balo = thấy balo cộng dồn >= 0.5 giây HOẶC >= 30% số frame
     (người đi về phía camera che balo phần lớn thời gian nên chỉ dùng tỉ lệ sẽ bỏ sót);
     màu áo = màu xuất hiện nhiều nhất. Nhờ vậy kết quả không "chớp" theo từng frame.
  5. Ảnh mỗi người: chọn frame thấy trọn người (không chạm mép khung, đủ keypoint đầu-vai-chân, ít bị che),
     cắt từ frame sạch (chưa vẽ box) đã làm mờ đầu, có lề; tên file ghi phút:giây của frame đó.
  6. Trang web docs/demo/index.html: KHÔNG ghi trước tổng số; bộ đếm chạy theo video — người khớp truy vấn
     hiện ra đúng lúc app phát hiện họ trong video.
"""
from __future__ import annotations

import argparse
import html
import json
import subprocess
from collections import Counter
from pathlib import Path

import cv2
import imageio_ffmpeg
from ultralytics import YOLO

from attributes import COLOR_VI, balo_score_on_crop, blur_heads, iou, match_pose, pose_people, upper_color

ROOT = Path(__file__).resolve().parents[1]
MIN_FRAMES = 5
BALO_RATIO = 0.3
BALO_MIN_SEC = 0.5          # tổng thời gian thấy balo (giây) để tính là đeo balo
HEAD, SHOULDERS, ANKLES = (0, 1, 2, 3, 4), (5, 6), (15, 16)


def fmt_t(sec: float) -> str:
    return f"{int(sec // 60):02d}:{int(sec % 60):02d}"


def full_body_score(box, pose, others, W, H, has_balo):
    """Điểm chọn frame để cắt ảnh. 0 nếu KHÔNG thấy trọn người."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    if x1 < 4 or y1 < 4 or x2 > W - 4 or y2 > H - 4:          # chạm mép khung -> bị cắt mất một phần
        return 0.0
    if h < 1.6 * w:                                           # người đứng đủ dáng thì cao gấp ~2–4 lần bề rộng
        return 0.0
    if pose is None:
        return 0.0
    kxy, kc = pose
    if min(kc[i] for i in ANKLES) < 0.3 or max(kc[i] for i in ANKLES) < 0.5 \
            or max(kc[i] for i in SHOULDERS) < 0.5 or max(kc[i] for i in HEAD) < 0.3:
        return 0.0                                            # thiếu chân / vai / đầu -> bị che hoặc khuất
    if max(kxy[i][1] for i in ANKLES) < y1 + 0.8 * h or max(kxy[i][1] for i in ANKLES) > H - 6:
        return 0.0                                            # mắt cá không ở đáy người hoặc sát mép dưới khung
    overlap = max((iou(box, o) for o in others), default=0.0)
    if overlap > 0.25:                                        # bị người khác che / đứng chồng
        return 0.0
    return h * (1 - overlap) * (1.3 if has_balo else 1.0)


def crop_person(img, box, pose=None):
    """Cắt người có lề; nới box theo keypoint (đầu, chân) để không mất phần nào của người."""
    x1, y1, x2, y2 = box
    if pose is not None:
        pts = [pose[0][i] for i in range(17) if pose[1][i] >= 0.3]
        if pts:
            x1, x2 = min(x1, min(q[0] for q in pts)), max(x2, max(q[0] for q in pts))
            y1, y2 = min(y1, min(q[1] for q in pts) - 0.08 * (y2 - y1)), max(y2, max(q[1] for q in pts) + 0.04 * (y2 - y1))
    mx, my = 0.12 * (x2 - x1), 0.06 * (y2 - y1)
    H, W = img.shape[:2]
    return img[max(0, int(y1 - my)):min(H, int(y2 + my)), max(0, int(x1 - mx)):min(W, int(x2 + mx))].copy()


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
    for old in (out / "nguoi").glob("*.jpg"):
        old.unlink()

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.set(cv2.CAP_PROP_POS_MSEC, a.start * 1000)
    n_total = int(a.seconds * fps)
    W, H = int(cap.get(3)), int(cap.get(4))
    writer = cv2.VideoWriter(str(out / "demo_tmp.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps / a.stride, (W, H))

    tracks = {}
    per_frame = []                                            # (giây trong video demo, số người trong khung)
    for i in range(n_total):
        ok, frame = cap.read()
        if not ok:
            break
        if i % a.stride:
            continue
        t = a.start + i / fps
        r = det.track(frame, persist=True, conf=0.25, classes=[0], tracker=str(ROOT / "src/tracker.yaml"),
                      verbose=False)[0]
        boxes = r.boxes.xyxy.tolist()
        ids = r.boxes.id.int().tolist() if r.boxes.id is not None else [None] * len(boxes)
        people = [(b, tid) for b, tid in zip(boxes, ids) if tid is not None]
        owners = set()
        for k, (b, _) in enumerate(people):
            x1, y1, x2, y2 = b
            mx, my = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
            crop = frame[max(0, int(y1 - my)):int(y2 + my), max(0, int(x1 - mx)):int(x2 + mx)]
            if crop.size and balo_score_on_crop(world, crop, 0) >= conf_balo:
                owners.add(k)
        poses = pose_people(pose, frame)
        clean = blur_heads(frame, boxes, poses)
        # video gốc có chữ ngày giờ + địa chỉ ở góc dưới phải -> làm mờ trước khi xuất
        oy, ox = int(0.74 * H), int(0.72 * W)
        clean[oy:, ox:] = cv2.GaussianBlur(clean[oy:, ox:], (51, 51), 0)
        shown = clean.copy()                                  # frame để vẽ box; ảnh người cắt từ `clean`
        for k, (b, tid) in enumerate(people):
            tr = tracks.setdefault(tid, {"frames": 0, "balo": 0, "colors": Counter(), "t0": t, "t1": t,
                                         "t_balo": None, "score": -1.0, "thumb": None, "t_thumb": None, "full": False})
            tr["frames"] += 1
            tr["t1"] = t
            if k in owners:
                tr["balo"] += 1
                tr["t_balo"] = t if tr["t_balo"] is None else tr["t_balo"]
            p = match_pose(b, poses)
            color, _ = upper_color(frame, p, [int(v) for v in b])
            if color:
                tr["colors"][color] += 1
            # ảnh đại diện: ưu tiên frame thấy trọn người; chưa có frame nào trọn thì tạm lấy frame người lớn nhất
            s = full_body_score(b, p, [o for o, _ in people if o is not b], W, H, k in owners)
            cand = s if s > 0 else -1.0 / max(1.0, (b[3] - b[1]))
            if (s > 0 and (not tr["full"] or s > tr["score"])) or (not tr["full"] and cand > tr["score"]):
                tr.update(score=s if s > 0 else cand, thumb=crop_person(clean, b, p), t_thumb=t, full=s > 0)
            x1, y1, x2, y2 = (int(v) for v in b)
            lab = f"#{tid}" + (" balo" if k in owners else "") + (f" {color}" if color else "")
            col = (0, 140, 255) if k in owners else (0, 200, 0)
            cv2.rectangle(shown, (x1, y1), (x2, y2), col, 2)
            cv2.putText(shown, lab, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
        cv2.putText(shown, f"t={fmt_t(t)}  nguoi trong khung={len(people)}", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        per_frame.append((round(t - a.start, 2), len(people)))
        writer.write(shown)
    writer.release()
    # mp4v không phát được trên trình duyệt/GitHub -> chuyển sang H.264
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(out / "demo_tmp.mp4"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "28", str(out / "demo.mp4")], check=True)
    (out / "demo_tmp.mp4").unlink()

    people = []
    for tid, tr in tracks.items():
        if tr["frames"] < MIN_FRAMES:
            continue
        has_balo = int(tr["balo"] >= BALO_MIN_SEC * fps / a.stride or tr["balo"] / tr["frames"] >= BALO_RATIO)
        color = tr["colors"].most_common(1)[0][0] if tr["colors"] else ""
        people.append({"id": tid, "frames": tr["frames"], "balo": has_balo, "ti_le_balo": round(tr["balo"] / tr["frames"], 2),
                       "mau_ao": color, "tu": fmt_t(tr["t0"]), "den": fmt_t(tr["t1"]),
                       "xuat_hien": round(tr["t0"] - a.start, 2),                       # giây trong video demo
                       "thay_balo": round(tr["t_balo"] - a.start, 2) if tr["t_balo"] is not None else None,
                       "anh_luc": fmt_t(tr["t_thumb"]), "anh_giay": round(tr["t_thumb"] - a.start, 2),
                       "tron_nguoi": tr["full"], "thumb": tr["thumb"]})
    people.sort(key=lambda p: p["xuat_hien"])
    # ảnh của MỌI người (để trang web tìm theo câu nhập); tên file ghi phút:giây của frame cắt
    for p in people:
        p["anh"] = f"nguoi/nguoi_{p['id']}_{p['anh_luc'].replace(':', 'm')}s.jpg"
        cv2.imwrite(str(out / p["anh"]), p.pop("thumb"))
    match = [p for p in people if (a.balo is None or p["balo"] == a.balo) and (a.ao is None or p["mau_ao"] == a.ao)]
    query = " ".join(x for x in [("người đeo balo" if a.balo == 1 else "người không balo" if a.balo == 0 else ""),
                                 (f"áo {COLOR_VI[a.ao].split('/')[0]}" if a.ao else "")] if x) or "tất cả"

    summary = {"video": Path(a.video).name, "doan": f"{fmt_t(a.start)}–{fmt_t(a.start + a.seconds)}", "truy_van": query,
               "so_nguoi_xac_nhan": len(people), "so_nguoi_deo_balo": sum(p["balo"] for p in people),
               "so_nguoi_khop": len(match), "nguong_balo": conf_balo, "nguoi": people}
    (out / "ket_qua.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    write_page(out, summary, people, per_frame, a.start)

    print(f"Truy vấn: {query}")
    print(f"{len(people)} người xác nhận ({sum(p['tron_nguoi'] for p in people)} có ảnh trọn người) · "
          f"{summary['so_nguoi_deo_balo']} đeo balo · {len(match)} người khớp")
    for p in match:
        print(f"  người #{p['id']:>4}  {p['tu']}–{p['den']}  ảnh lúc {p['anh_luc']} (trọn người: {p['tron_nguoi']})  "
              f"balo={p['balo']} ({p['ti_le_balo']:.0%})  áo={COLOR_VI.get(p['mau_ao'], '?')}")
    print(f"Trang web: {out / 'index.html'} · video: {out / 'demo.mp4'}")


def write_page(out, summary, people, per_frame, start):
    """Trang kết quả: ô nhập câu tìm kiếm; số đếm và ảnh người hiện ra THEO thời gian video (không ghi trước tổng số)."""
    data = {"start": start, "query": summary["truy_van"], "frames": per_frame,
            "people": [{**p, "mau_vi": COLOR_VI.get(p["mau_ao"], "?")} for p in people]}
    (out / "index.html").write_text(PAGE.replace("__VIDEO__", html.escape(summary["video"]))
                                    .replace("__DOAN__", summary["doan"])
                                    .replace("__DATA__", json.dumps(data, ensure_ascii=False)), encoding="utf-8")


PAGE = """<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>TìmNgười · tìm người trong video</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1b2430;--mute:#66758a;--line:#dde3ea;--acc:#e07800;--ok:#1a9c5b;--blue:#2563eb}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font-family:"Segoe UI",Roboto,Arial,sans-serif}
header{padding:16px 24px;border-bottom:1px solid var(--line);background:var(--card)}
h1{margin:0;font-size:22px}header p{margin:4px 0 0;color:var(--mute);font-size:14px}
.search{display:flex;gap:8px;margin-top:12px}
.search input{flex:1;font-size:17px;padding:11px 14px;border:1.5px solid var(--line);border-radius:10px;outline:none}
.search input:focus{border-color:var(--blue)}
.search button{font-size:16px;padding:0 20px;border:0;border-radius:10px;background:var(--blue);color:#fff;cursor:pointer}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}
.chips button{font-size:13px;padding:4px 10px;border:1px solid var(--line);background:#fff;border-radius:99px;cursor:pointer;color:var(--ink)}
.chips button:hover{border-color:var(--blue)}
.parsed{margin-top:8px;font-size:14px;color:var(--mute)}.parsed b{color:var(--ink)}
.parsed .bad{color:#b3261e}
main{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(320px,1fr);gap:20px;padding:20px 24px}
@media(max-width:900px){main{grid-template-columns:1fr;padding:16px}}
video{width:100%;border-radius:10px;background:#000;display:block}
.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-top:12px}
.stat{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.stat b{display:block;font-size:34px;line-height:1.1}.stat span{font-size:13px;color:var(--mute)}
.stat.hit b{color:var(--acc)}
.side h2{font-size:16px;margin:0 0 6px}.hint{font-size:13px;color:var(--mute);margin:0 0 10px}
.mode{font-size:13px;color:var(--mute);margin-bottom:10px;display:flex;gap:14px}
.list{display:grid;grid-template-columns:repeat(auto-fill,minmax(140px,1fr));gap:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:8px;cursor:pointer;
  display:flex;flex-direction:column;gap:3px;font-size:13px;animation:pop .35s ease}
.card:hover{border-color:var(--acc)}
.card img{width:100%;height:230px;object-fit:contain;background:#eceff3;border-radius:6px}
.card .t{font-weight:700;color:var(--acc)}.card .m{color:var(--mute)}
.warn{color:#b3261e;font-size:12px}
@keyframes pop{from{opacity:0;transform:translateY(6px)}to{opacity:1}}
.empty{color:var(--mute);font-size:14px;padding:16px;border:1px dashed var(--line);border-radius:10px;text-align:center}
.legend{font-size:13px;color:var(--mute);margin-top:8px}.legend i{display:inline-block;width:12px;height:12px;border-radius:2px;vertical-align:-1px;margin:0 4px 0 10px}
</style></head><body>
<header><h1>TìmNgười · tìm người trong video camera</h1>
<p>Video __VIDEO__ · đoạn __DOAN__ · đầu người đã được làm mờ</p>
<form class="search" id="f"><input id="q" placeholder="Nhập mô tả, ví dụ: người đeo balo áo đen" autocomplete="off"><button>Tìm</button></form>
<div class="chips" id="chips"></div>
<div class="parsed" id="parsed"></div></header>
<main>
<section>
  <video id="v" src="demo.mp4" controls muted playsinline preload="metadata"></video>
  <div class="legend">Box<i style="background:#ff8c00"></i>đeo balo<i style="background:#00c800"></i>không balo · nhãn: ID, balo, màu áo</div>
  <div class="stats">
    <div class="stat"><b id="now">0</b><span>người đang trong khung</span></div>
    <div class="stat"><b id="seen">0</b><span>người đã xuất hiện (ID theo dõi)</span></div>
    <div class="stat hit"><b id="hit">0</b><span>người khớp câu tìm</span></div>
  </div>
</section>
<section class="side">
  <h2>Kết quả</h2>
  <div class="mode"><label><input type="radio" name="m" value="live" checked> theo video (đếm dần khi phát)</label>
    <label><input type="radio" name="m" value="all"> cả đoạn đã xử lý</label></div>
  <p class="hint">Ảnh cắt trọn người, ghi thời điểm cắt · bấm vào ảnh để tua video tới lúc đó.</p>
  <div class="list" id="list"></div>
  <div class="empty" id="empty"></div>
</section>
</main>
<script>
const D=__DATA__, v=document.getElementById('v'), list=document.getElementById('list'), $=id=>document.getElementById(id);
const COLORS=[["den",/\\b(den|mau toi)\\b/],["trang",/\\b(trang)\\b/],["xam",/\\b(xam|ghi|bac)\\b/],["do",/\\b(do|hong|do do|man)\\b/],
  ["xanh",/\\b(xanh|tim|blue|navy)\\b/],["vang_nau",/\\b(vang|nau|be|kem|cam)\\b/]];
const NAME={den:"đen",trang:"trắng",xam:"xám",do:"đỏ/hồng",xanh:"xanh",vang_nau:"vàng/nâu/be"};
const norm=s=>s.toLowerCase().normalize('NFD').replace(/[\\u0300-\\u036f]/g,'').replace(/đ/g,'d').replace(/[^a-z0-9 ]/g,' ').replace(/\\s+/g,' ').trim();
function parse(text){const s=' '+norm(text)+' ';let balo=null;
  if(/\\b(khong|ko|k|chang|khong co) (deo |mang |co |)(balo|ba lo|cap|tui)\\b/.test(s))balo=0;
  else if(/\\b(balo|ba lo|cap sach|deo cap|backpack)\\b/.test(s))balo=1;
  // màu áo: đọc phần sau chữ "ao" (nếu có), dừng ở từ chỉ món đồ khác -> "balo đen" không bị hiểu là áo đen
  let part=s;const m=s.match(/\\bao\\b(.*)/);if(m)part=m[1];
  const cut=part.split(/\\b(balo|ba lo|cap|tui|quan|giay|mu|non)\\b/)[0];
  let ao=null;for(const [k,re] of COLORS){if(re.test(' '+cut+' ')){
    if(k==='xanh'&&!m&&!/\\b(xanh|blue|navy)\\b/.test(cut))continue;   // "tim" không sau chữ áo = "tìm", không phải "tím"
    ao=k;break}}
  return {balo,ao}}
let Q={balo:null,ao:null};
function describe(q){const p=[];if(q.balo===1)p.push('<b>đeo balo</b>');if(q.balo===0)p.push('<b>không đeo balo</b>');
  if(q.ao)p.push('<b>áo '+NAME[q.ao]+'</b>');return p.length?'App hiểu: '+p.join(' + '):'<span class="bad">Không nhận ra điều kiện nào (thử: balo, không balo, áo đen/trắng/xám/đỏ/xanh/vàng…) — đang hiện tất cả</span>'}
const ok=p=>(Q.balo===null||p.balo===Q.balo)&&(Q.ao===null||p.mau_ao===Q.ao);
const when=p=>(Q.balo===1&&p.thay_balo!==null)?p.thay_balo:p.xuat_hien;          // lúc app phát hiện người khớp
const mmss=s=>{s=Math.max(0,s+D.start);return String(Math.floor(s/60)).padStart(2,'0')+':'+String(Math.floor(s%60)).padStart(2,'0')};
function card(p){const d=document.createElement('div');d.className='card';
  d.innerHTML=`<img src="${p.anh}" alt="Người #${p.id}" loading="lazy"><span class="t">Ảnh lúc ${p.anh_luc}</span>
  <b>Người #${p.id}</b><span class="m">Phát hiện lúc ${mmss(when(p))} · có mặt ${p.tu} → ${p.den}</span>
  <span>${p.balo?'đeo balo':'không balo'} (${Math.round(p.ti_le_balo*100)}% frame) · áo ${p.mau_vi}</span>
  ${p.tron_nguoi?'':'<span class="warn">chưa có frame thấy trọn người</span>'}`;
  d.onclick=()=>{v.currentTime=p.anh_giay;v.pause()};return d}
let key='';
function render(){const live=document.querySelector('input[name=m]:checked').value==='live',t=v.currentTime+0.05;
  let n=0;for(const [ft,c] of D.frames){if(ft<=t)n=c;else break} $('now').textContent=n;
  $('seen').textContent=D.people.filter(p=>p.xuat_hien<=t).length;
  const hits=D.people.filter(p=>ok(p)&&(!live||when(p)<=t)).sort((a,b)=>(b.tron_nguoi-a.tron_nguoi)||(when(a)-when(b)));
  if(live)hits.sort((a,b)=>when(b)-when(a));
  $('hit').textContent=hits.length;
  const k=hits.map(p=>p.id).join(',')+live;if(k!==key){key=k;list.replaceChildren(...hits.map(card))}
  $('empty').style.display=hits.length?'none':'block';
  $('empty').textContent=live?'Chưa phát hiện ai khớp — bấm phát video.':'Không có ai khớp trong đoạn đã xử lý.'}
function search(text){$('q').value=text;Q=parse(text);$('parsed').innerHTML=describe(Q);key='';render()}
$('f').onsubmit=e=>{e.preventDefault();search($('q').value)};
["người đeo balo","người đeo balo áo đen","không đeo balo","áo trắng","người đeo balo áo xám","áo xanh không balo"].forEach(x=>{
  const b=document.createElement('button');b.textContent=x;b.onclick=()=>search(x);$('chips').appendChild(b)});
document.querySelectorAll('input[name=m]').forEach(r=>r.onchange=()=>{key='';render()});
['timeupdate','seeked','loadedmetadata'].forEach(e=>v.addEventListener(e,render));
(function loop(){if(!v.paused)render();requestAnimationFrame(loop)})();
search(D.query==='tất cả'?'':D.query);
</script></body></html>
"""


if __name__ == "__main__":
    main()
