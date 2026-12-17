"""Benchmark the 14-finding pre-trained backbone on the OFFICIAL NIH test split
(25,596 images, patient-disjoint) so it can be compared with the literature.
Images are read straight from the parquet shards (nothing extra written)."""
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lungscreen.data import build_transforms  # noqa: E402
from lungscreen.model import CXRNet  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NIH = ROOT / "data/nih"


def main(ckpt=ROOT / "runs/pretrain_nih14/pretrain.pth"):
    dev = torch.device("cuda")
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    labels = ck["labels"]
    model = CXRNet(ck["arch"], len(labels), pretrained=False, dropout=0.0)
    model.load_state_dict(ck["state_dict"])
    model.to(dev).eval()
    tf = build_transforms(False)
    test = set((NIH / "meta/test_list.txt").read_text().split())
    d = pd.read_csv(NIH / "meta/Data_Entry_2017_v2020.csv").set_index("Image Index")
    names, probs, batch, bnames = [], [], [], []

    def flush():
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            probs.append(torch.sigmoid(model(torch.stack(batch).to(dev)).float()).cpu().numpy())
        names.extend(bnames)
        batch.clear()
        bnames.clear()

    for f in sorted((NIH / "parquet").glob("*.parquet")):
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=["patient_id", "scan_id", "image"]).to_pydict()
            for pid, sid, im in zip(t["patient_id"], t["scan_id"], t["image"]):
                n = f"{int(pid):08d}_{int(sid):03d}.png"
                if n in test:
                    batch.append(tf(Image.open(io.BytesIO(im["bytes"])).convert("L")))
                    bnames.append(n)
                    if len(batch) == 128:
                        flush()
    if batch:
        flush()
    P = np.concatenate(probs)
    lab = d.loc[names, "Finding Labels"].str.split("|")
    Y = np.array([[int(l in s) for l in labels] for s in lab])
    aucs = {l: float(roc_auc_score(Y[:, i], P[:, i])) for i, l in enumerate(labels)}
    res = {"n_test_images": len(names), "mean_auc": float(np.mean(list(aucs.values()))), "auc": aucs}
    out = ROOT / "runs/pretrain_nih14/official_test_auc.json"
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
