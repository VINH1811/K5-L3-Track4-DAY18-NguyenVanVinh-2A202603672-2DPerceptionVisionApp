"""Phần lõi dùng chung cho đo và app.

- balo_score_on_crop : điểm "đeo balo" của một ảnh người (detector tự train hoặc YOLO-World zero-shot)
- torso_box / upper_color : keypoint vai + hông (YOLO26n-pose) -> vùng thân áo -> màu áo
- blur_heads : keypoint mũi, mắt, tai -> làm mờ vùng đầu (riêng tư khi xuất ảnh/demo)
"""
from __future__ import annotations

import cv2
import numpy as np

CANVAS = 640
GRAY = (114, 114, 114)
COLOR_VI = {"den": "đen", "trang": "trắng", "xam": "xám", "do": "đỏ/hồng", "xanh": "xanh", "vang_nau": "vàng/nâu/be"}


def on_canvas(crop):
    """Đặt ảnh người lên nền xám 640x640 ở ĐÚNG tỉ lệ gốc, để người có cỡ gần giống lúc train trên cả khung hình."""
    h, w = crop.shape[:2]
    s = min(1.0, (CANVAS - 20) / max(h, w))
    if s < 1:
        crop = cv2.resize(crop, (int(w * s), int(h * s)))
        h, w = crop.shape[:2]
    canvas = np.full((CANVAS, CANVAS, 3), GRAY, np.uint8)
    y0, x0 = (CANVAS - h) // 2, (CANVAS - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = crop
    return canvas, (x0, y0, w, h)


def balo_score_on_crop(model, crop, balo_cls: int) -> float:
    """Điểm cao nhất của box balo nằm (tâm) trong vùng người. Không có box -> 0."""
    canvas, (x0, y0, w, h) = on_canvas(crop)
    r = model.predict(canvas, imgsz=CANVAS, conf=0.01, classes=[balo_cls], verbose=False)[0]
    best = 0.0
    for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        if x0 <= cx <= x0 + w and y0 <= cy <= y0 + h:
            best = max(best, c)
    return best


def balo_prob(cls_model, crop) -> float:
    """Xác suất lớp co_balo của bộ phân loại YOLO26n-cls tự train."""
    r = cls_model.predict(crop, verbose=False)[0]
    idx = {v: k for k, v in r.names.items()}["co_balo"]
    return float(r.probs.data[idx])


# ------------------------------------------------------------------ màu áo từ keypoint
L_SH, R_SH, L_HIP, R_HIP = 5, 6, 11, 12
HEAD = (0, 1, 2, 3, 4)


def torso_box(kp_xy, kp_conf, person_box, min_conf=0.3):
    """Hộp thân áo từ vai và hông. Thiếu keypoint -> dùng dải 20–55% chiều cao người."""
    x1, y1, x2, y2 = person_box
    pts = [kp_xy[i] for i in (L_SH, R_SH, L_HIP, R_HIP) if kp_conf[i] >= min_conf]
    if len(pts) >= 3:
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        bx1, bx2, by1, by2 = min(xs), max(xs), min(ys), max(ys)
        pad_x = 0.15 * (bx2 - bx1)
        return int(bx1 + pad_x), int(by1 + 0.1 * (by2 - by1)), int(bx2 - pad_x), int(by2 - 0.1 * (by2 - by1)), True
    h, w = y2 - y1, x2 - x1
    return int(x1 + 0.25 * w), int(y1 + 0.20 * h), int(x2 - 0.25 * w), int(y1 + 0.55 * h), False


def color_of_pixels(bgr) -> str:
    """Gán mỗi điểm ảnh vào một nhóm màu theo HSV rồi lấy đa số."""
    if bgr.size == 0:
        return ""
    hsv = cv2.cvtColor(bgr.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(int)
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    groups = np.full(len(h), "xanh", dtype=object)
    groups[(h < 8) | (h >= 150)] = "do"
    groups[(h >= 8) & (h < 30)] = "vang_nau"
    groups[s < 45] = "xam"
    groups[(s < 45) & (v >= 170)] = "trang"
    groups[v < 60] = "den"
    vals, counts = np.unique(groups, return_counts=True)
    return str(vals[counts.argmax()])


def upper_color(img, pose_result_or_none, person_box):
    """Màu áo của người trong person_box. pose_result: (kp_xy, kp_conf) của người đó hoặc None."""
    if pose_result_or_none is None:
        kp_xy, kp_conf = np.zeros((17, 2)), np.zeros(17)
    else:
        kp_xy, kp_conf = pose_result_or_none
    x1, y1, x2, y2, used_kp = torso_box(kp_xy, kp_conf, person_box)
    H, W = img.shape[:2]
    x1, x2, y1, y2 = max(0, x1), min(W, x2), max(0, y1), min(H, y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return "", used_kp
    return color_of_pixels(img[y1:y2, x1:x2]), used_kp


def pose_people(pose_model, img):
    """Chạy pose một lần: trả list (box xyxy, kp_xy (17,2), kp_conf (17,))."""
    r = pose_model.predict(img, conf=0.25, verbose=False)[0]
    if r.keypoints is None or len(r.boxes) == 0:
        return []
    return list(zip(r.boxes.xyxy.tolist(), r.keypoints.xy.cpu().numpy(), r.keypoints.conf.cpu().numpy()))


def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def match_pose(person_box, poses, min_iou=0.3):
    best, best_iou = None, min_iou
    for box, kxy, kc in poses:
        v = iou(person_box, box)
        if v > best_iou:
            best, best_iou = (kxy, kc), v
    return best


# ------------------------------------------------------------------ riêng tư
def blur_heads(img, person_boxes, poses):
    """Làm mờ vùng đầu của mọi người: ưu tiên keypoint đầu, thiếu thì dùng 22% trên của box người."""
    out = img.copy()
    H, W = out.shape[:2]
    regions = []
    for box in person_boxes:
        pose = match_pose(box, poses)
        x1, y1, x2, y2 = box
        if pose is not None and (pose[1][list(HEAD)] >= 0.3).sum() >= 2:
            pts = pose[0][[i for i in HEAD if pose[1][i] >= 0.3]]
            cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
            r = max(0.35 * (x2 - x1), 8)
            regions.append((cx - r, cy - 1.2 * r, cx + r, cy + r))
        else:
            regions.append((x1, y1, x2, y1 + 0.22 * (y2 - y1)))
    for rx1, ry1, rx2, ry2 in regions:
        rx1, ry1, rx2, ry2 = max(0, int(rx1)), max(0, int(ry1)), min(W, int(rx2)), min(H, int(ry2))
        if rx2 - rx1 > 2 and ry2 - ry1 > 2:
            k = max(9, (rx2 - rx1) // 2 * 2 + 1)
            out[ry1:ry2, rx1:rx2] = cv2.GaussianBlur(out[ry1:ry2, rx1:rx2], (k, k), 0)
    return out
