"""Paper figures. Palette: validated categorical slots 1-3 (blue/orange/aqua,
CVD-safe all-pairs), single-hue sequential blue for matrices."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list("seq", ["#f3f8fe", "#257de0", "#0b2f5c"])

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#bdbdbd",
    "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.titleweight": "bold",
    "axes.titlesize": 11, "legend.frameon": False, "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def confusion(cm, names, path, title="Confusion matrix (test set)"):
    cm = np.asarray(cm)
    norm = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.grid(False)
    ax.imshow(norm, cmap=BLUES, vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            c = "white" if norm[i, j] > 0.55 else TEXT
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j] * 100:.1f}%", ha="center", va="center", color=c, fontsize=9)
    ax.set_xticks(range(len(names)), names, rotation=15)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True (row-normalised %)")
    ax.set_title(title)
    fig.savefig(path)
    plt.close(fig)


def roc(y, prob, names, aucs, path, title="ROC one-vs-rest (test set)"):
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for c, n in enumerate(names):
        fpr, tpr, _ = roc_curve((np.asarray(y) == c).astype(int), np.asarray(prob)[:, c])
        ax.plot(fpr, tpr, color=SERIES[c], lw=2, label=f"{n}  AUC {aucs[c]:.3f}")
    ax.plot([0, 1], [0, 1], color="#9e9e9e", lw=1, ls="--")
    ax.set_xlabel("1 - Specificity (FPR)")
    ax.set_ylabel("Sensitivity (TPR)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.legend(loc="lower right")
    ax.set_title(title)
    fig.savefig(path)
    plt.close(fig)


def reliability(prob_raw, prob_cal, y, path, bins=10):
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for p, lab, col in [(prob_raw, "Before temperature scaling", SERIES[1]),
                        (prob_cal, "After temperature scaling", SERIES[0])]:
        conf, cor = p.max(1), (p.argmax(1) == y)
        edges = np.linspace(0, 1, bins + 1)
        xs, ys = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (conf > lo) & (conf <= hi)
            if m.sum() > 20:
                xs.append(conf[m].mean())
                ys.append(cor[m].mean())
        ax.plot(xs, ys, marker="o", ms=5, lw=2, color=col, label=lab)
    ax.plot([0, 1], [0, 1], color="#9e9e9e", lw=1, ls="--", label="Perfect calibration")
    ax.set_xlabel("Displayed confidence")
    ax.set_ylabel("Observed accuracy")
    ax.legend(loc="upper left")
    ax.set_title("Reliability diagram (test set)")
    fig.savefig(path)
    plt.close(fig)


def history(df, path):
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    axs[0].plot(df.epoch, df.train_loss, color=SERIES[0], lw=2, label="Train loss")
    axs[0].plot(df.epoch, df.val_loss, color=SERIES[1], lw=2, label="Validation loss")
    axs[0].set_xlabel("Epoch")
    axs[0].set_title("Loss")
    axs[0].legend()
    axs[1].plot(df.epoch, df.val_macro_auc, color=SERIES[0], lw=2, label="Val macro-AUC")
    axs[1].plot(df.epoch, df.val_bal_acc, color=SERIES[2], lw=2, label="Val balanced accuracy")
    axs[1].set_xlabel("Epoch")
    axs[1].set_title("Validation metrics")
    axs[1].legend()
    fig.savefig(path)
    plt.close(fig)


def grouped_bars(groups, series, values, path, title, ylabel="Score"):
    """values[s][g]. Thin bars, 2px gap, direct value labels."""
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    n = len(series)
    w = 0.8 / n
    x = np.arange(len(groups))
    for i, s in enumerate(series):
        b = ax.bar(x + (i - (n - 1) / 2) * w, values[i], w * 0.94, color=SERIES[i], label=s,
                   edgecolor="white", linewidth=1)
        ax.bar_label(b, fmt="%.2f", fontsize=8, color=TEXT2, padding=2)
    ax.set_xticks(x, groups)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=n, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.savefig(path)
    plt.close(fig)
