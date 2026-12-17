"""Clinically meaningful evaluation: per-class sensitivity/specificity, AUC,
bootstrap confidence intervals and probability calibration."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score,
                             roc_auc_score)


def per_class(y, pred, k):
    cm = confusion_matrix(y, pred, labels=list(range(k)))
    out = []
    for c in range(k):
        tp = cm[c, c]
        fn = cm[c].sum() - tp
        fp = cm[:, c].sum() - tp
        tn = cm.sum() - tp - fn - fp
        out.append({
            "sensitivity": tp / max(tp + fn, 1),
            "specificity": tn / max(tn + fp, 1),
            "ppv": tp / max(tp + fp, 1),
            "npv": tn / max(tn + fn, 1),
            "support": int(cm[c].sum()),
        })
    return out, cm


def summary(y, prob, classes):
    y = np.asarray(y)
    prob = np.asarray(prob)
    pred = prob.argmax(1)
    k = len(classes)
    pc, cm = per_class(y, pred, k)
    aucs = [roc_auc_score((y == c).astype(int), prob[:, c]) for c in range(k)]
    for c in range(k):
        pc[c]["auc"] = aucs[c]
        pc[c]["f1"] = f1_score(y == c, pred == c)
    return {
        "accuracy": float((pred == y).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "macro_auc": float(np.mean(aucs)),
        "per_class": {classes[c]: pc[c] for c in range(k)},
        "confusion_matrix": cm.tolist(),
        "ece": expected_calibration_error(prob, y),
    }


def bootstrap_ci(y, prob, fn, n=1000, seed=0, alpha=0.05):
    """Percentile bootstrap CI of a metric fn(y, prob) -> float."""
    rng = np.random.default_rng(seed)
    y, prob = np.asarray(y), np.asarray(prob)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < prob.shape[1]:
            continue
        vals.append(fn(y[i], prob[i]))
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def expected_calibration_error(prob, y, bins=15):
    prob, y = np.asarray(prob), np.asarray(y)
    conf = prob.max(1)
    correct = (prob.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Temperature scaling (Guo et al., 2017) fitted on the validation set so
    that the displayed percentages are calibrated probabilities."""
    lg = torch.tensor(logits, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(lg / log_t.exp(), yt)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().item())


def threshold_for_sensitivity(y_bin, score, target=0.90):
    """Lowest-FP operating point that still reaches the target sensitivity."""
    pos = np.sort(np.asarray(score)[np.asarray(y_bin) == 1])
    if len(pos) == 0:
        return 0.5
    idx = int(np.floor((1 - target) * len(pos)))
    return float(pos[max(idx, 0)])
