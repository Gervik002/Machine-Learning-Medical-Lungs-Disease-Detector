"""Dataset, preprocessing and transforms shared by training and inference."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .config import CLASSES, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD

try:
    import cv2
except ImportError:  # CLAHE is optional
    cv2 = None


def load_cxr(path_or_file) -> Image.Image:
    """Open a chest X-ray as an 8-bit grayscale PIL image.

    Supports PNG/JPG and, when pydicom is installed, DICOM (.dcm).
    """
    name = getattr(path_or_file, "filename", None) or str(path_or_file)
    if name.lower().endswith(".dcm"):
        import pydicom  # optional dependency

        ds = pydicom.dcmread(path_or_file)
        arr = ds.pixel_array.astype(np.float32)
        lo, hi = np.percentile(arr, (0.5, 99.5))
        arr = np.clip((arr - lo) / max(hi - lo, 1e-6), 0, 1)
        if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
            arr = 1.0 - arr  # inverted grayscale
        return Image.fromarray((arr * 255).astype(np.uint8), mode="L")
    return Image.open(path_or_file).convert("L")


def apply_clahe(img: Image.Image, clip: float = 2.0) -> Image.Image:
    if cv2 is None:
        return img
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
    return Image.fromarray(clahe.apply(np.asarray(img.convert("L"))))


class CLAHE:
    """Picklable transform (Windows DataLoader workers cannot pickle lambdas)."""

    def __init__(self, clip: float = 2.0):
        self.clip = clip

    def __call__(self, img):
        return apply_clahe(img, self.clip)


def color_saturation(img_rgb: Image.Image) -> float:
    """Mean HSV saturation (0-1). X-rays are ~0; colour photos are not."""
    hsv = np.asarray(img_rgb.convert("RGB").convert("HSV"), dtype=np.float32)
    return float(hsv[..., 1].mean() / 255.0)


def build_transforms(train: bool, image_size: int = IMAGE_SIZE, clahe: bool = True):
    """Identical deterministic preprocessing for train/val/test/inference.

    Augmentations are mild and anatomically plausible. Horizontal flips are
    deliberately NOT used: a flipped CXR puts the heart on the right
    (dextrocardia), which is not a realistic variation.
    """
    pre = [CLAHE()] if clahe else []
    if train:
        aug = [
            transforms.RandomResizedCrop(image_size, scale=(0.80, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomAffine(degrees=7, translate=(0.04, 0.04)),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
        ]
    else:
        aug = [transforms.Resize((image_size, image_size))]
    post = [
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    return transforms.Compose(pre + aug + post)


class ManifestDataset(Dataset):
    """Reads a manifest CSV with columns: path, label (class name)."""

    def __init__(self, manifest: pd.DataFrame, transform=None):
        self.paths = manifest["path"].tolist()
        self.targets = [CLASSES.index(c) for c in manifest["label"]]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = load_cxr(self.paths[idx])
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(self.targets[idx], dtype=torch.long)
