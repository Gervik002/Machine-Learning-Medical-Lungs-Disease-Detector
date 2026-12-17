"""Pick normal reference X-rays for the web app's side-by-side comparison.

Chooses PA-view, NIH 'No Finding' TEST images that the model also scores as
confidently normal, adults 30-60 y. NIH ChestX-ray14 images are public
(no use restrictions; cite Wang et al. 2017). Saved at 512 px into static/reference/.
"""
import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def main(a):
    pred = pd.read_csv(ROOT / a.run / "eval" / "test_predictions.csv")
    man = pd.read_csv(ROOT / "data/nih/manifest.csv").set_index("image")
    pred = pred[(pred.label == "NORMAL") & (pred.view == "PA")]
    pred["age"] = pred.image.map(man.age)
    pred = pred[(pred.age >= 30) & (pred.age <= 60)].sort_values("p_NORMAL", ascending=False)
    out = ROOT / "static" / "reference"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    picked = pred.drop_duplicates("patient_id").head(a.n)
    for i, r in enumerate(picked.itertuples(), 1):
        Image.open(man.loc[r.image, "path"]).convert("L").resize((512, 512), Image.LANCZOS).save(out / f"normal_{i}_{r.image}")
    print(picked[["image", "p_NORMAL", "age"]])

    # Demo samples (correctly classified test cases; lesion/pneumonia prefer ones
    # with radiologist boxes so the Grad-CAM box can be compared visually).
    allp = pd.read_csv(ROOT / a.run / "eval" / "test_predictions.csv")
    boxed = set(pd.read_csv(ROOT / "data/nih/bbox_test.csv").image)
    sd = ROOT / "static" / "samples"
    shutil.rmtree(sd, ignore_errors=True)
    sd.mkdir(parents=True)
    for cls in ["NORMAL", "PNEUMONIA", "LUNG_LESION"]:
        c = allp[(allp.label == cls) & (allp.pred == cls) & ~allp.image.isin(picked.image)].copy()
        c["boxed"] = c.image.isin(boxed)
        c = c.sort_values(["boxed", f"p_{cls}"], ascending=False)
        r = c.iloc[0]
        shutil.copy(man.loc[r.image, "path"], sd / f"{cls.lower()}_{r.image}")
        print("sample", cls, r.image, round(r[f"p_{cls}"], 3), "boxed" if r.boxed else "")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/densenet121")
    ap.add_argument("--n", type=int, default=4)
    main(ap.parse_args())
