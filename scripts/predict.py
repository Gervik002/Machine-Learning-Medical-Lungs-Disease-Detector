"""Command-line prediction with Grad-CAM overlay.

  py scripts/predict.py path/to/cxr.png --out result.png
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lungscreen.config import CLASSES, DISPLAY_NAMES  # noqa: E402
from lungscreen.data import build_transforms, load_cxr  # noqa: E402
from lungscreen.explain import cam_to_boxes, grad_cam, overlay  # noqa: E402
from lungscreen.model import load_checkpoint  # noqa: E402


def main(a):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_checkpoint(a.model, device)
    img = load_cxr(a.image)
    x = build_transforms(False, ck["image_size"], ck["clahe"])(img).unsqueeze(0).to(device)
    with torch.no_grad():
        prob = torch.softmax(model(x) / ck["temperature"], 1)[0].cpu().numpy()
    for c, p in zip(CLASSES, prob):
        print(f"{DISPLAY_NAMES[c]:<42s} {p * 100:6.2f}%")
    abn = 1 - prob[0]
    print(f"P(abnormal) = {abn:.3f}  -> {'FLAG for radiologist review' if abn >= ck['screen_threshold'] else 'not flagged'}"
          f" (threshold {ck['screen_threshold']:.3f})")
    if a.out:
        focus = 1 + int(np.argmax(prob[1:]))
        cam, _ = grad_cam(model, x, focus)
        g = cv2.resize(np.asarray(img), (512, 512))
        cam = cv2.resize(cam, (512, 512))
        cv2.imwrite(a.out, overlay(g, cam, cam_to_boxes(cam), label=CLASSES[focus]))
        print("saved", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--model", default="runs/densenet121/model.pth")
    ap.add_argument("--out", default=None)
    main(ap.parse_args())
