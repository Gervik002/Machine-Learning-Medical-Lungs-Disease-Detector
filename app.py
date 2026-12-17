"""LungScreen AI - web app for chest X-ray screening support.

Run:  py app.py --model runs/densenet121/model.pth
Open: http://127.0.0.1:5000

Uploads are processed in memory only and never written to disk.
"""
import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from flask import Flask, jsonify, render_template, request

from lungscreen.config import CLASSES, DISPLAY_NAMES
from lungscreen.data import build_transforms, color_saturation, load_cxr
from lungscreen.explain import cam_to_boxes, grad_cam, overlay
from lungscreen.model import load_checkpoint

ROOT = Path(__file__).resolve().parent
ALLOWED = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".dcm"}
DISPLAY = 512  # display resolution of returned images
BOX_COLORS = {"PNEUMONIA": (0, 140, 255), "LUNG_LESION": (60, 60, 230)}  # BGR orange / red
# Text burned into the image by OpenCV (Latin glyphs only, so Japanese uses the English label).
BOX_LABELS = {"id": {"PNEUMONIA": "Pneumonia", "LUNG_LESION": "Lesi"},
              "en": {"PNEUMONIA": "Pneumonia", "LUNG_LESION": "Lesion"},
              "ja": {"PNEUMONIA": "Pneumonia", "LUNG_LESION": "Lesion"}}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024
STATE = {}


def fail(code, message, status=400):
    """Error response: `code` is translated by the browser (static/js/i18n.js), `error` is a fallback."""
    return jsonify(error=message, code=code), status


@app.errorhandler(413)
def too_large(_):
    return fail("too_large", "File too large (max 25 MB).", 413)


def b64png(bgr):
    ok, buf = cv2.imencode(".png", bgr)
    return "data:image/png;base64," + base64.b64encode(buf).decode()


def load_model(path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_checkpoint(path, device)
    metrics_path = Path(path).parent / "eval" / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else None
    STATE.update(model=model, ck=ck, device=device, metrics=metrics,
                 tf=build_transforms(False, ck["image_size"], ck["clahe"]))


def model_card():
    ck, m = STATE["ck"], STATE["metrics"]
    card = {"arch": ck["arch"], "classes": ck["classes"], "image_size": ck["image_size"],
            "screen_threshold": ck["screen_threshold"], "temperature": ck["temperature"],
            "dataset": "NIH ChestX-ray14 (NIH Clinical Center), patient-level split"}
    if m:
        ft = m["full_test"]
        card.update(n_test=m["n_test"], macro_auc=ft["macro_auc"], macro_auc_ci95=ft["macro_auc_ci95"],
                    per_class={c: {"auc": ft["per_class"][c]["auc"],
                                   "sensitivity": ft["per_class"][c]["sensitivity"],
                                   "specificity": ft["per_class"][c]["specificity"]} for c in CLASSES},
                    screening=m["screening"], localization=m.get("localization"))
    return card


@app.get("/")
def index():
    refs = sorted(p.name for p in (ROOT / "static" / "reference").glob("*.png"))
    return render_template("index.html", refs=refs, display_names=DISPLAY_NAMES)


@app.get("/api/model")
def api_model():
    return jsonify(model_card())


@app.post("/api/analyze")
def analyze():
    f = request.files.get("file")
    if f is None or not f.filename:
        return fail("no_file", "No file was uploaded.")
    if Path(f.filename).suffix.lower() not in ALLOWED:
        return fail("bad_format", "Unsupported format. Use PNG, JPG, TIFF, or DICOM (.dcm).")
    try:
        if f.filename.lower().endswith(".dcm"):
            img = load_cxr(f)
            sat = 0.0
        else:
            from PIL import Image
            raw = Image.open(f.stream)
            sat = color_saturation(raw)
            img = raw.convert("L")
    except Exception:
        return fail("unreadable", "The file could not be read as an image.")

    warnings = []  # codes, translated in the browser
    lang = request.form.get("lang", "id")
    if sat > 0.12:
        return fail("color_image", "The image appears to be in colour, probably not a chest X-ray.", 422)
    w, h = img.size
    if not 0.6 < w / h < 1.6:
        warnings.append("aspect_ratio")
    if min(w, h) < 224:
        warnings.append("low_resolution")

    model, ck, dev = STATE["model"], STATE["ck"], STATE["device"]
    x = STATE["tf"](img).unsqueeze(0).to(dev)
    with torch.no_grad():
        logits = model(x).float()
    prob = torch.softmax(logits / ck["temperature"], 1)[0].cpu().numpy()
    pred = int(prob.argmax())
    abnormal = float(1 - prob[0])
    flagged = abnormal >= ck["screen_threshold"]
    uncertain = float(prob.max()) < 0.5

    # Explain the most likely abnormal class whenever the case is flagged.
    focus = None
    if flagged or pred != 0:
        focus = 1 + int(np.argmax(prob[1:]))
    gray = cv2.resize(np.asarray(img), (DISPLAY, DISPLAY), interpolation=cv2.INTER_AREA)
    images = {"original": b64png(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))}
    boxes_out = []
    if focus is not None:
        cam, _ = grad_cam(model, x, focus)
        cam = cv2.resize(cam, (DISPLAY, DISPLAY), interpolation=cv2.INTER_LINEAR)
        boxes = cam_to_boxes(cam)
        name = CLASSES[focus]
        col = BOX_COLORS[name]
        label = BOX_LABELS.get(lang, BOX_LABELS["id"])[name]
        images["overlay"] = b64png(overlay(gray, cam, boxes, col, label))
        images["boxes"] = b64png(overlay(gray, None, boxes, col, label))
        images["heatmap"] = b64png(overlay(gray, cam, (), col))
        boxes_out = [{"x": b[0] / DISPLAY, "y": b[1] / DISPLAY, "w": b[2] / DISPLAY, "h": b[3] / DISPLAY,
                      "score": b[4]} for b in boxes]

    return jsonify(
        probabilities={c: float(p) for c, p in zip(CLASSES, prob)},
        prediction=CLASSES[pred],
        abnormal_probability=abnormal,
        flagged=bool(flagged),
        uncertain=bool(uncertain),
        explained_class=CLASSES[focus] if focus is not None else None,
        boxes=boxes_out,
        images=images,
        warnings=warnings,
        threshold=ck["screen_threshold"],
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/densenet121/model.pth")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    a = ap.parse_args()
    load_model(a.model)
    app.run(host=a.host, port=a.port, debug=False)
