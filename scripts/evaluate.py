"""Evaluate a trained checkpoint on the held-out, patient-disjoint NIH test set.

Produces (in <run>/eval/):
  metrics.json                all numbers used in the report
  confusion_matrix.png, roc.png, reliability.png, history.png
  localization_examples.png   Grad-CAM boxes vs radiologist boxes
  test_predictions.csv
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lungscreen import plots  # noqa: E402
from lungscreen.config import CLASSES  # noqa: E402
from lungscreen.data import ManifestDataset, build_transforms, load_cxr  # noqa: E402
from lungscreen.explain import cam_to_boxes, grad_cam, iou, overlay, pointing_hit  # noqa: E402
from lungscreen.metrics import bootstrap_ci, summary  # noqa: E402
from lungscreen.model import load_checkpoint  # noqa: E402


THRESHOLDS = (0.4, 0.5, 0.6, 0.7, 0.8)


def logits_for(model, df, tf, device, bs=64, workers=2):
    dl = DataLoader(ManifestDataset(df, tf), bs, shuffle=False, num_workers=workers)
    out = []
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        for x, _ in dl:
            out.append(model(x.to(device)).float().cpu())
    return torch.cat(out).numpy()


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def main(a):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = Path(a.run)
    ev = run / "eval"
    ev.mkdir(exist_ok=True)
    model, ck = load_checkpoint(run / "model.pth", device)
    assert ck["classes"] == CLASSES, "checkpoint class order differs from config"
    T, thr = ck["temperature"], ck["screen_threshold"]
    tf = build_transforms(False, ck["image_size"], ck["clahe"])

    man = pd.read_csv(a.manifest)
    te = man[man.split == "test"].reset_index(drop=True)
    y = np.array([CLASSES.index(c) for c in te.label])
    z = logits_for(model, te, tf, device, workers=a.workers)
    p_raw, p = softmax(z), softmax(z / T)

    R = {"run": str(run), "arch": ck["arch"], "temperature": T, "n_test": int(len(te)),
         "test_counts": te.label.value_counts().to_dict()}
    R["full_test"] = summary(y, p, CLASSES)
    R["full_test"]["ece_before_temperature"] = summary(y, p_raw, CLASSES)["ece"]
    mac = lambda yy, pp: np.mean([roc_auc_score(yy == c, pp[:, c]) for c in range(len(CLASSES))])  # noqa: E731
    R["full_test"]["macro_auc_ci95"] = bootstrap_ci(y, p, mac, n=a.boot)
    for c, n in enumerate(CLASSES):
        R["full_test"]["per_class"][n]["auc_ci95"] = bootstrap_ci(
            y, p, lambda yy, pp, c=c: roc_auc_score(yy == c, pp[:, c]), n=a.boot)

    # Balanced subset, same size/format as v1 (400 per class) for readability.
    rng = np.random.default_rng(0)
    idx = np.concatenate([rng.choice(np.where(y == c)[0], 400, replace=False) for c in range(len(CLASSES))])
    R["balanced_400"] = summary(y[idx], p[idx], CLASSES)

    # Screening operating point (threshold chosen on validation, applied blind to test).
    ab_true, ab_score = (y != 0).astype(int), 1 - p[:, 0]
    flag = ab_score >= thr
    R["screening"] = {
        "threshold": thr, "target_sensitivity_val": ck["target_sensitivity"],
        "sensitivity": float(flag[ab_true == 1].mean()), "specificity": float((~flag)[ab_true == 0].mean()),
        "auc_abnormal_vs_normal": float(roc_auc_score(ab_true, ab_score)),
        "lesion_sensitivity": float(flag[y == 2].mean()), "pneumonia_sensitivity": float(flag[y == 1].mean()),
    }

    # Confounder check 1: performance stratified by view (PA vs AP).
    R["by_view"] = {}
    for v in ["PA", "AP"]:
        m = (te.view == v).values
        R["by_view"][v] = {"n": int(m.sum()),
                           **{f"auc_{n}": float(roc_auc_score(y[m] == c, p[m, c])) for c, n in enumerate(CLASSES)}}
    # Confounder check 2: among NORMAL images, can the abnormal score tell AP from PA?
    nm = y == 0
    R["shortcut_view_auc_within_normals"] = float(roc_auc_score((te.view[nm] == "AP").astype(int), ab_score[nm]))

    out = te[["image", "label", "view", "patient_id"]].copy()
    for c, n in enumerate(CLASSES):
        out[f"p_{n}"] = p[:, c]
    out["pred"] = [CLASSES[i] for i in p.argmax(1)]
    out.to_csv(ev / "test_predictions.csv", index=False)

    # --- Weakly-supervised localisation vs radiologist boxes ---
    bb = pd.read_csv(a.bbox)
    bb = bb[bb.finding.isin(["Mass", "Nodule", "Pneumonia"])].reset_index(drop=True)
    loc, gallery = [], {"Mass": [], "Nodule": [], "Pneumonia": []}
    for _, r in bb.iterrows():
        img = load_cxr(r.path)
        x = tf(img).unsqueeze(0).to(device)
        c = 1 if r.finding == "Pneumonia" else 2
        cam, _ = grad_cam(model, x, c)
        boxes = cam_to_boxes(cam)
        gt = [r.x, r.y, r.w, r.h]
        best = max([iou(b, gt) for b in boxes], default=0.0)
        rec = {"finding": r.finding, "hit": pointing_hit(cam, gt), "iou": best, "gt_area_frac": r.w * r.h / cam.size}
        for t in THRESHOLDS:  # sensitivity analysis (reported, not tuned)
            rec[f"iou@{t}"] = max([iou(b, gt) for b in cam_to_boxes(cam, rel_thresh=t)], default=0.0)
        loc.append(rec)
        if len(gallery[r.finding]) < 4:
            s = 336 / cam.shape[0]
            g = np.asarray(img.resize((336, 336)))
            cam_big = cv2.resize(cam, (336, 336))
            vis = overlay(g, cam_big, [[int(v * s) for v in b[:4]] + [b[4]] for b in boxes], label="AI")
            x0, y0, w0, h0 = (int(v * s) for v in gt)
            cv2.rectangle(vis, (x0, y0), (x0 + w0, y0 + h0), (60, 200, 60), 2)
            cv2.putText(vis, f"{r.finding} | hit={'Y' if loc[-1]['hit'] else 'N'} IoU={best:.2f}", (6, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            gallery[r.finding].append(vis)
    L = pd.DataFrame(loc)
    R["localization"] = {}
    for f, g in L.groupby("finding"):
        R["localization"][f] = {"n": int(len(g)), "pointing_game": float(g.hit.mean()),
                                "mean_best_iou": float(g.iou.mean()), "hit_iou_0.1": float((g.iou >= 0.1).mean()),
                                # chance level of a random point: box area / image area
                                "random_point_baseline": float(g.gt_area_frac.mean()),
                                "mean_iou_by_threshold": {str(t): float(g[f"iou@{t}"].mean()) for t in THRESHOLDS}}
    rows = [np.hstack(v) for v in gallery.values() if len(v) == 4]
    if rows:
        cv2.imwrite(str(ev / "localization_examples.png"), np.vstack(rows))

    ft = R["full_test"]
    plots.confusion(ft["confusion_matrix"], CLASSES, ev / "confusion_matrix.png")
    plots.roc(y, p, CLASSES, [ft["per_class"][n]["auc"] for n in CLASSES], ev / "roc.png")
    plots.reliability(p_raw, p, y, ev / "reliability.png")
    if (run / "history.csv").exists():
        plots.history(pd.read_csv(run / "history.csv"), ev / "history.png")
    (ev / "metrics.json").write_text(json.dumps(R, indent=2, default=float))
    print(json.dumps({k: R[k] for k in ["screening", "by_view", "shortcut_view_auc_within_normals", "localization"]}, indent=1))
    print("macro AUC", ft["macro_auc"], ft["macro_auc_ci95"], "bal acc", ft["balanced_accuracy"], "macro F1", ft["macro_f1"])
    print("balanced-400 acc", R["balanced_400"]["accuracy"], "macro F1", R["balanced_400"]["macro_f1"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/densenet121")
    ap.add_argument("--manifest", default="data/nih/manifest.csv")
    ap.add_argument("--bbox", default="data/nih/bbox_test.csv")
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--workers", type=int, default=2)
    main(ap.parse_args())
