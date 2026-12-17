"""Domain pre-training: 14-finding multi-label DenseNet on all NIH non-test images.

Learns chest-X-ray specific features (CheXNet-style) before the 3-class
fine-tune in scripts/train.py --init. Test patients are never used; the
validation patients are the same as in the 3-class manifest.

  py scripts/prepare_nih.py --extract-all
  py scripts/pretrain_nih14.py --out runs/pretrain_nih14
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
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lungscreen.data import build_transforms, load_cxr  # noqa: E402
from lungscreen.model import CXRNet  # noqa: E402

NIH14 = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia",
         "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia"]


class MultiLabel(Dataset):
    def __init__(self, df, tf):
        self.p = df.path.tolist()
        self.y = torch.tensor(df[NIH14].values, dtype=torch.float32)
        self.tf = tf

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        return self.tf(load_cxr(self.p[i])), self.y[i]


def main(a):
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(a.manifest)
    tr, va = m[m.split == "train"], m[m.split == "val"]
    kw = dict(num_workers=a.workers, pin_memory=True, persistent_workers=True)
    dl_tr = DataLoader(MultiLabel(tr, build_transforms(True)), a.batch, shuffle=True, drop_last=True, **kw)
    dl_va = DataLoader(MultiLabel(va, build_transforms(False)), a.batch * 2, **kw)

    model = CXRNet(a.arch, len(NIH14), pretrained=True, dropout=0.0).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * len(dl_tr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    scaler = torch.amp.GradScaler()
    crit = torch.nn.BCEWithLogitsLoss()
    best = 0
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        model.train()
        for x, y in dl_tr:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        model.eval()
        P, Y = [], []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for x, y in dl_va:
                P.append(torch.sigmoid(model(x.to(dev)).float()).cpu())
                Y.append(y)
        P, Y = torch.cat(P).numpy(), torch.cat(Y).numpy()
        aucs = {f: roc_auc_score(Y[:, i], P[:, i]) for i, f in enumerate(NIH14) if 0 < Y[:, i].sum() < len(Y)}
        mean = float(np.mean(list(aucs.values())))
        print(json.dumps({"epoch": ep, "val_mean_auc": round(mean, 4),
                          **{k: round(v, 3) for k, v in aucs.items() if k in ("Mass", "Nodule", "Pneumonia")},
                          "sec": round(time.time() - t0)}), flush=True)
        if mean > best:
            best = mean
            torch.save({"arch": a.arch, "labels": NIH14, "state_dict": model.state_dict(), "val_aucs": aucs},
                       out / "pretrain.pth")
    print("best val mean AUC", best)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/nih/manifest_nih14.csv")
    ap.add_argument("--arch", default="densenet121")
    ap.add_argument("--out", default="runs/pretrain_nih14")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    main(ap.parse_args())
