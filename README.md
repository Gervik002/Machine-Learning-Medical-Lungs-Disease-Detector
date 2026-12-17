# LungScreen AI — Chest X-ray Screening Assistant (v2)

Deep-learning screening support for chest radiographs with three outputs —
**Normal**, **Pneumonia**, and **Lung lesion (nodule/mass, suspicious for cancer)** —
plus Grad-CAM heatmaps, bounding boxes, calibrated probabilities and a
side-by-side comparison with a normal reference X-ray, served as a hospital web app.

> **Research prototype.** Clinical decision **support**, not a diagnosis.
> Not validated on local hospital data yet — do not use for patient care.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](#setup)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c)](https://pytorch.org/)
[![Flask](https://img.shields.io/badge/Flask-3.x-000000)](https://flask.palletsprojects.com/)
[![Dataset](https://img.shields.io/badge/Dataset-NIH%20ChestX--ray14-0e7490)](https://nihcc.app.box.com/v/ChestXray-NIHCC)

![LungScreen AI web app — lung lesion case](docs/screenshots/app_lesion.png)

The full review of v1, the list of fixes, dataset survey, related-work comparison
and v2 results are in **`docs/LungScreen_v2_Laporan_Pembaruan.pdf`** (Bahasa Indonesia, 19 pages).

## What it does

* **Three-class screening** on adult chest X-rays from a single source (NIH ChestX-ray14): Normal, Pneumonia, Lung lesion.
* **Calibrated probabilities** via temperature scaling fitted on the validation split, with an explicit screening operating point (abnormal vs normal).
* **Explainability** with exact Grad-CAM on the final feature map, CAM-derived boxes and overlay images; boxes are reported as *weakly supervised* and scored against NIH radiologist boxes.
* **Patient-friendly web UI** (Bahasa Indonesia, English, 日本語): upload, reference comparison, probability panel, heatmap/box overlay and printable report. Uploads are processed in memory only and never saved to disk.
* **Honest evaluation**: patient-level split, official NIH test list, bootstrap 95% CIs, sensitivity/specificity/PPV/NPV, ECE, PA/AP view confounder analysis and a random-point baseline for localisation.

## Results (NIH official patient-disjoint test list, 13,364 images)

| Configuration | Macro-AUC (95% CI) | AUC Pneumonia | AUC Lung lesion |
|---|---|---|---|
| A1 ImageNet init, fully balanced sampling | 0.704 (0.693–0.714) | 0.639 | 0.735 |
| A2 ImageNet init, sqrt-balanced sampling | 0.744 (0.734–0.753) | 0.737 | 0.751 |
| **A3 NIH-14 domain pre-training + sqrt sampling (final)** | **0.784 (0.775–0.792)** | **0.789** | **0.792** |

* Backbone (14-finding) on the full official NIH test split (25,596 images): mean AUC **0.808** (Mass 0.818, Nodule 0.750, Pneumonia 0.725).
* Per-class AUC (A3): Normal 0.770, Pneumonia 0.789, Lung lesion 0.792; balanced accuracy 57.6%, macro-F1 0.510.
* Grad-CAM pointing game vs radiologist boxes: Mass 28.2% (random 4.2%), Pneumonia 30.8% (random 9.4%), Nodule 5.1% (random 0.5%, 224 px limit).
* Screening mode (threshold chosen on validation, applied blind to test): sensitivity 96.9%, specificity 20.8% — sensitivity is high but specificity is low, so the operating point **must be recalibrated on local hospital data**.
* Calibration did not transfer perfectly: ECE went from 0.036 before to 0.067 after temperature scaling (T = 0.87); reported as-is in the report.

## What changed from v1 (summary)

| Problem in v1 | Fix in v2 |
|---|---|
| Each class came from a different source (Kaggle paediatric pneumonia, NIH, …) → model can learn the *hospital*, not the disease | All 3 classes from one source (NIH ChestX-ray14), adult, same scanners |
| Class order differed between scripts (`ImageFolder` alphabetical vs hard-coded list) → mislabeled plots | `lungscreen/config.py` single source of truth; class order stored in checkpoint |
| Best epoch selected on the **test** set | Patient-level train/val/test split; selection on validation only |
| Train used CLAHE, web app did not | Same `build_transforms()` everywhere |
| Only accuracy/precision/recall reported | AUC + 95% bootstrap CI, sensitivity/specificity, balanced accuracy, calibration (ECE), screening operating point, view-stratified confounder check |
| "Percentage of disease" = raw softmax | Temperature-scaled (calibrated) probabilities, labelled as such |
| Grad-CAM thresholds relabelled as "infiltrat / bronchogram / efusi" (not clinically valid) | Removed; Grad-CAM boxes evaluated against NIH radiologist boxes (pointing game, IoU) |
| `templates/index.html` missing, Flask `debug=True` | New accessible hospital UI, uploads processed in memory, `debug=False` |

Old code and results are kept in `legacy/` for reference.

## Repository layout

```
lungscreen/        library: config, data, model, explain (Grad-CAM), metrics, plots
scripts/
  prepare_nih.py           build patient-level manifest from NIH ChestX-ray14
  pretrain_nih14.py        14-finding domain pre-training (no test patients)
  eval_nih14.py            backbone benchmark on official NIH test split
  train.py                 train + temperature scaling + screening threshold
  evaluate.py              test metrics, CIs, figures, localisation vs radiologist boxes
  predict.py               CLI prediction with overlay
  make_reference_images.py pick normal reference X-rays for the UI
  build_report.py          generate the PDF report
app.py                     Flask web app
templates/, static/        UI (CSS, JS, i18n, reference/sample X-rays)
design-system/             UI design tokens (ui-ux-pro-max)
runs/<arch>/               history.csv, train_log.txt, eval/ (metrics.json + figures)
runs/pretrain_nih14/       pre-training log and official NIH-14 test AUC
legacy/                    v1 code and results
docs/                      v2 report (PDF), figures and screenshots
data/                      local only (gitignored): NIH images, metadata, manifests
```

> **Model weights** (`runs/*/model.pth`, `runs/pretrain_nih14/pretrain.pth`, ~28 MB each)
> are **not committed** because of size. Reproduce them with the commands below, or
> contact the author through GitHub if you need the trained checkpoints.

## Setup

Requires Python 3.10+.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
# For CUDA, install the PyTorch build matching your driver first, see pytorch.org
# Optional: pydicom for DICOM upload support
py -m pip install pydicom
```

## Data (NIH ChestX-ray14, public)

```bash
mkdir -p data/nih/parquet data/nih/meta
# images (224 px, ~2.4 GB, CC0 mirror of the NIH release)
for i in 0 1 2 3 4 5; do curl -L -o data/nih/parquet/train-0000$i-of-00006.parquet \
  https://huggingface.co/datasets/chehablab/NIHChestXR/resolve/main/data/train-0000$i-of-00006.parquet; done
# official metadata, patient-level test list and radiologist boxes
for f in Data_Entry_2017_v2020.csv test_list.txt train_val_list.txt BBox_List_2017.csv; do curl -L -o data/nih/meta/$f \
  https://huggingface.co/datasets/alkzar90/NIH-Chest-X-ray-dataset/resolve/main/data/$f; done
py scripts/prepare_nih.py --extract-all
```

Original source: <https://nihcc.app.box.com/v/ChestXray-NIHCC> — cite
Wang et al., *ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on
Weakly-Supervised Classification and Localization of Common Thorax Diseases*, CVPR 2017.

Dataset splits produced by `prepare_nih.py` (no patient overlap, verified by assertion):

| Split | Normal | Pneumonia | Lung lesion | Total |
|---|---:|---:|---:|---:|
| Train | 42,747 | 676 | 6,871 | 50,294 |
| Validation | 7,753 | 127 | 1,211 | 9,091 |
| Test (official NIH test list) | 9,861 | 503 | 3,000 | 13,364 |

## Train / evaluate / run

```bash
py scripts/pretrain_nih14.py --out runs/pretrain_nih14               # 14-finding domain pre-training (~20 min, RTX 5060 Ti)
py scripts/eval_nih14.py                                             # benchmark backbone on official NIH test split
py scripts/train.py --arch densenet121 --init runs/pretrain_nih14/pretrain.pth \
    --out runs/densenet121 --balance-power 0.5 --lr 5e-5 --samples-per-epoch 8000 --epochs 20 --patience 5
py scripts/evaluate.py --run runs/densenet121
py scripts/build_report.py                                           # regenerates docs/LungScreen_v2_Laporan_Pembaruan.pdf
py scripts/make_reference_images.py --run runs/densenet121
py app.py --model runs/densenet121/model.pth                         # http://127.0.0.1:5000
py scripts/predict.py some_cxr.png --out overlay.png
```

The web UI is available in Bahasa Indonesia (default), English and Japanese: use the switch in the top bar
(the choice is remembered) or open `/?lang=en` / `/?lang=ja`. All interface text lives in `static/js/i18n.js`.

To reproduce the ablation rows A1/A2, run `scripts/train.py` without `--init`, with `--balance-power 1.0`
(A1) or `--balance-power 0.5` (A2), then `scripts/evaluate.py` on each run.

## Limitations

* NIH labels are NLP-mined from reports (noisy); "Lung lesion" = Mass/Nodule, not biopsy-proven cancer.
* 224 px input limits small-nodule detection; boxes are weakly supervised (Grad-CAM), not a validated lesion contour.
* The screening threshold and temperature were fitted on validation and transfer imperfectly to test (sensitivity 96.9%, specificity 20.8%; ECE worsened after scaling).
* View position (PA vs AP) is a residual confounder: AUC is lower on AP images, and within normal images the abnormal score separates AP from PA with AUC 0.551.
* No external validation yet on Indonesian hospital data — required before any clinical use.
* Next steps: external validation, VinDr-CXR / NODE21 for supervised boxes, and a proper box detector (see the report, section 7).

## Author

**Nathanael** — [github.com/Gervik002](https://github.com/Gervik002)

Research project: *Machine Learning Medical Lungs Disease Detector* — conference paper in preparation.
