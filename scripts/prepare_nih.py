"""Build the v2 dataset from NIH ChestX-ray14 (single source, patient-level split).

Inputs (see README "Data"):
  data/nih/parquet/*.parquet   HF mirror chehablab/NIHChestXR (224x224, CC0)
  data/nih/meta/Data_Entry_2017_v2020.csv, test_list.txt, BBox_List_2017.csv

Outputs:
  data/nih/images/<Image Index>.png   eligible images only
  data/nih/manifest.csv               path,label,patient_id,view,age,sex,split
  data/nih/bbox_test.csv              radiologist boxes (scaled to 224 px)

Why a single source? In v1 every class came from a different dataset/hospital
(Kaggle paediatric pneumonia, NIH, ...). A CNN can then score well by
recognising the *hospital/scanner* instead of the disease (shortcut learning,
Zech et al. 2018; DeGrave et al. 2021). Here all three classes come from the
same hospital and scanners, so source cannot leak into the label.
"""
import argparse
import io
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lungscreen.config import NIH_LABEL_RULES  # noqa: E402

ORIG = 1024  # NIH PNG release resolution; bbox coordinates refer to it
NIH14 = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia",
         "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia"]


def assign_class(labels: str):
    s = set(labels.split("|"))
    if s == NIH_LABEL_RULES["NORMAL"]:
        return "NORMAL"
    pneu = bool(s & NIH_LABEL_RULES["PNEUMONIA"])
    les = bool(s & NIH_LABEL_RULES["LUNG_LESION"])
    if pneu and not les:
        return "PNEUMONIA"
    if les and not pneu:
        return "LUNG_LESION"
    return None  # both or neither -> excluded (ambiguous for a single-label model)


def main(a):
    root = Path(a.root)
    meta = root / "meta"
    d = pd.read_csv(meta / "Data_Entry_2017_v2020.csv")
    test_ids = set((meta / "test_list.txt").read_text().split())
    d["label"] = d["Finding Labels"].map(assign_class)
    d = d[d["label"].notna()].copy()
    d["split"] = np.where(d["Image Index"].isin(test_ids), "test", "trainval")

    # Patient-level train/val split inside the official train_val list.
    rng = np.random.default_rng(a.seed)
    tv = d[d.split == "trainval"]
    patients = tv["Patient ID"].unique()
    rng.shuffle(patients)
    val_p = set(patients[: int(len(patients) * a.val_frac)])
    d.loc[(d.split == "trainval") & d["Patient ID"].isin(val_p), "split"] = "val"
    d.loc[d.split == "trainval", "split"] = "train"

    # Multi-label manifest of ALL non-test images (same patient split) for
    # domain pre-training on the 14 NIH findings (scripts/pretrain_nih14.py).
    full = pd.read_csv(meta / "Data_Entry_2017_v2020.csv")
    full = full[~full["Image Index"].isin(test_ids)].copy()
    full["split"] = np.where(full["Patient ID"].isin(val_p), "val", "train")
    for f in NIH14:
        full[f] = full["Finding Labels"].str.split("|").map(lambda s, f=f: int(f in s))

    wanted = set(d["Image Index"])
    if a.extract_all:
        wanted |= set(full["Image Index"])
    bbox = pd.read_csv(meta / "BBox_List_2017.csv").iloc[:, :6]
    bbox.columns = ["image", "finding", "x", "y", "w", "h"]
    wanted |= set(bbox["image"])  # localisation set is evaluated regardless of class rules

    out = root / "images"
    out.mkdir(exist_ok=True)
    n = 0
    for f in sorted((root / "parquet").glob("*.parquet")):
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=["patient_id", "scan_id", "image"]).to_pydict()
            for pid, sid, im in zip(t["patient_id"], t["scan_id"], t["image"]):
                name = f"{int(pid):08d}_{int(sid):03d}.png"
                if name in wanted:
                    p = out / name
                    if not p.exists():
                        Image.open(io.BytesIO(im["bytes"])).convert("L").save(p)
                    n += 1
        print(f"{f.name}: {n} images so far", flush=True)

    d["path"] = [str(out / x) for x in d["Image Index"]]
    d = d[[os.path.exists(p) for p in d["path"]]]
    man = d.rename(columns={"Image Index": "image", "Patient ID": "patient_id",
                            "View Position": "view", "Patient Age": "age",
                            "Patient Gender": "sex", "Finding Labels": "nih_labels"})
    man = man[["image", "path", "label", "nih_labels", "patient_id", "view", "age", "sex", "split"]]
    man.to_csv(root / "manifest.csv", index=False)

    if a.extract_all:
        full["path"] = [str(out / x) for x in full["Image Index"]]
        full = full[[os.path.exists(p) for p in full["path"]]]
        full[["Image Index", "path", "Patient ID", "View Position", "split"] + NIH14].rename(
            columns={"Image Index": "image", "Patient ID": "patient_id", "View Position": "view"}
        ).to_csv(root / "manifest_nih14.csv", index=False)
        print("manifest_nih14.csv:", full.split.value_counts().to_dict())

    s = a.size / ORIG
    bbox[["x", "y", "w", "h"]] *= s
    bbox["path"] = [str(out / x) for x in bbox["image"]]
    bbox.to_csv(root / "bbox_test.csv", index=False)

    print(pd.crosstab(man.label, man.split, margins=True))
    assert not (set(man[man.split == "train"].patient_id) & set(man[man.split == "test"].patient_id))
    assert not (set(man[man.split == "train"].patient_id) & set(man[man.split == "val"].patient_id))
    print("OK: no patient overlap between train / val / test")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/nih")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--extract-all", action="store_true",
                    help="also extract every non-test image for 14-label domain pre-training")
    main(ap.parse_args())
