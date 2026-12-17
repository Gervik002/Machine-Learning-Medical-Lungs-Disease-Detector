"""Grad-CAM, CAM -> bounding boxes, overlays and localisation metrics.

Important honesty note (also shown in the UI): Grad-CAM boxes are *weakly
supervised* -- the classifier was never shown a box. They indicate where the
model looked, not a validated lesion contour. Their agreement with
radiologist boxes is measured in `scripts/evaluate.py` (pointing game / IoU).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

try:
    import cv2
except ImportError:
    cv2 = None


def grad_cam(model, x: torch.Tensor, class_idx: int | None = None):
    """Returns (cam[H,W] in 0..1 at input resolution, logits[1,K])."""
    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        feats = model.features(x)
        feats.retain_grad()
        logits = model.head(feats)
        c = int(logits.argmax(1)) if class_idx is None else class_idx
        logits[0, c].backward()
        w = feats.grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * feats).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam.detach().cpu().numpy()
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam, logits.detach()


def cam_to_boxes(cam: np.ndarray, rel_thresh: float = 0.5, max_boxes: int = 2,
                 min_area_frac: float = 0.005):
    """Threshold the CAM and return up to `max_boxes` boxes [x, y, w, h, score],
    strongest first."""
    h, w = cam.shape
    mask = (cam >= rel_thresh).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    boxes = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < min_area_frac * h * w:
            continue
        score = float(cam[lab == i].max())
        boxes.append([int(x), int(y), int(bw), int(bh), score])
    boxes.sort(key=lambda b: -b[4])
    return boxes[:max_boxes]


def overlay(gray: np.ndarray, cam: np.ndarray | None, boxes=(), color=(0, 140, 255),
            label: str | None = None, alpha: float = 0.38):
    """gray: HxW uint8. Returns BGR uint8 image with heatmap + boxes."""
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if cam is not None:
        heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        m = (cam[..., None] > 0.2).astype(np.float32) * alpha
        img = (img * (1 - m) + heat * m).astype(np.uint8)
    t = max(2, img.shape[0] // 160)
    for i, b in enumerate(boxes):
        x, y, bw, bh = b[:4]
        cv2.rectangle(img, (x, y), (x + bw, y + bh), color, t, cv2.LINE_AA)
        if label:
            txt = f"{label} {i + 1}" if len(boxes) > 1 else label
            fs = img.shape[0] / 700
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
            ty = y - 4 if y - th - 6 > 0 else y + bh + th + 4
            cv2.rectangle(img, (x, ty - th - 4), (x + tw + 6, ty + 3), color, -1)
            cv2.putText(img, txt, (x + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def pointing_hit(cam: np.ndarray, gt, tol: int = 3) -> bool:
    """Pointing game (Zhang et al., 2018): CAM maximum inside GT box (+tol px)."""
    y, x = np.unravel_index(np.argmax(cam), cam.shape)
    return (gt[0] - tol <= x <= gt[0] + gt[2] + tol) and (gt[1] - tol <= y <= gt[1] + gt[3] + tol)
