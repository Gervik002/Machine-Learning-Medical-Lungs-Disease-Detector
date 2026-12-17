"""Train the v2 classifier.

Fixes vs v1:
  * model selection on a patient-level VALIDATION split (v1 picked the best
    epoch on the test set -> optimistic, leaked results)
  * identical preprocessing at train / test / inference time
  * class-balanced sampling, AMP, cosine LR, early stopping on macro-AUC
  * temperature scaling + screening threshold fitted on validation and stored
    inside the checkpoint so the web app shows calibrated percentages

Usage:
  py scripts/train.py --arch densenet121 --out runs/densenet121
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lungscreen.config import CLASSES  # noqa: E402
from lungscreen.data import ManifestDataset, build_transforms  # noqa: E402
from lungscreen.metrics import fit_temperature, summary, threshold_for_sensitivity  # noqa: E402
from lungscreen.model import CXRNet, save_checkpoint  # noqa: E402


def predict_logits(model, loader, device):
    model.eval()
    out, ys = [], []
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        for x, y in loader:
            out.append(model(x.to(device, non_blocking=True)).float().cpu())
            ys.append(y)
    return torch.cat(out).numpy(), torch.cat(ys).numpy()


def main(a):
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    man = pd.read_csv(a.manifest)
    tr, va = man[man.split == "train"], man[man.split == "val"]
    print(pd.crosstab(man.label, man.split))

    ds_tr = ManifestDataset(tr, build_transforms(True, a.size, a.clahe))
    ds_va = ManifestDataset(va, build_transforms(False, a.size, a.clahe))

    counts = np.bincount(ds_tr.targets, minlength=len(CLASSES))
    w_class = counts.astype(float) ** (-a.balance_power)
    sampler = WeightedRandomSampler(w_class[ds_tr.targets], num_samples=a.samples_per_epoch, replacement=True)
    kw = dict(num_workers=a.workers, pin_memory=True, persistent_workers=a.workers > 0)
    dl_tr = DataLoader(ds_tr, a.batch, sampler=sampler, drop_last=True, **kw)
    dl_va = DataLoader(ds_va, a.batch * 2, shuffle=False, **kw)

    model = CXRNet(a.arch, len(CLASSES), pretrained=True, dropout=a.dropout).to(device)

    if a.init:  # backbone from scripts/pretrain_nih14.py (our own NIH-train-only weights)
        sd = torch.load(a.init, map_location="cpu", weights_only=False)["state_dict"]
        sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
        missing = model.load_state_dict(sd, strict=False).missing_keys
        print("loaded init backbone from", a.init, "| new layers:", missing)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps = a.epochs * len(dl_tr)
    warm = len(dl_tr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    crit = nn.CrossEntropyLoss(label_smoothing=a.label_smoothing)

    best, bad, hist = -1.0, 0, []
    for ep in range(1, a.epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, y in dl_tr:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(y)
            n += len(y)
        logits, yv = predict_logits(model, dl_va, device)
        prob = torch.softmax(torch.tensor(logits), 1).numpy()
        m = summary(yv, prob, CLASSES)
        vloss = float(nn.functional.cross_entropy(torch.tensor(logits), torch.tensor(yv)))
        row = {"epoch": ep, "train_loss": tot / n, "val_loss": vloss, "val_macro_auc": m["macro_auc"],
               "val_bal_acc": m["balanced_accuracy"], "val_macro_f1": m["macro_f1"],
               **{f"val_auc_{c}": m["per_class"][c]["auc"] for c in CLASSES}, "sec": time.time() - t0}
        hist.append(row)
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
        if m["macro_auc"] > best:
            best, bad = m["macro_auc"], 0
            torch.save(model.state_dict(), out / "best_state.pt")
        else:
            bad += 1
            if bad >= a.patience:
                print(f"early stopping at epoch {ep}")
                break
    pd.DataFrame(hist).to_csv(out / "history.csv", index=False)

    # --- post-hoc calibration + operating point on VALIDATION only ---
    model.load_state_dict(torch.load(out / "best_state.pt", map_location=device))
    logits, yv = predict_logits(model, dl_va, device)
    T = fit_temperature(logits, yv)
    prob = torch.softmax(torch.tensor(logits / T), 1).numpy()
    abnormal = 1 - prob[:, 0]
    thr = threshold_for_sensitivity((yv != 0).astype(int), abnormal, a.target_sensitivity)
    val_m = summary(yv, prob, CLASSES)
    save_checkpoint(out / "model.pth", model, image_size=a.size, clahe=a.clahe, temperature=T,
                    screen_threshold=thr, target_sensitivity=a.target_sensitivity,
                    val_metrics=val_m, args=vars(a))
    (out / "best_state.pt").unlink()
    print(f"temperature={T:.3f}  screening threshold (abnormal prob) @ sens {a.target_sensitivity}: {thr:.3f}")
    print(f"best val macro-AUC {best:.4f}; saved {out / 'model.pth'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/nih/manifest.csv")
    ap.add_argument("--arch", default="densenet121",
                    choices=["densenet121", "resnet50", "efficientnet_b0", "convnext_tiny"])
    ap.add_argument("--out", default="runs/densenet121")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--balance-power", type=float, default=1.0,
                    help="sampler weight = count^-p (1 = fully class-balanced)")
    ap.add_argument("--samples-per-epoch", type=int, default=12000)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--target-sensitivity", type=float, default=0.90)
    ap.add_argument("--no-clahe", dest="clahe", action="store_false")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--init", default=None, help="pretrain.pth from scripts/pretrain_nih14.py")
    ap.add_argument("--seed", type=int, default=42)
    main(ap.parse_args())
