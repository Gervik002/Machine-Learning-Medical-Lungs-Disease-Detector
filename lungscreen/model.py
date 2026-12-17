"""Model factory + self-describing checkpoints."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from .config import CLASSES, IMAGE_SIZE


class CXRNet(nn.Module):
    """Backbone split into `features` (last conv map) and `head`.

    The explicit split makes Grad-CAM exact: we take gradients on the final
    feature map *after* its activation, instead of relying on forward hooks
    that can be corrupted by in-place ReLU (DenseNet calls F.relu(inplace=True)
    inside its forward, which the v1 Grad-CAM code silently depended on).
    """

    def __init__(self, arch: str = "densenet121", num_classes: int = len(CLASSES),
                 pretrained: bool = True, dropout: float = 0.2):
        super().__init__()
        self.arch = arch
        if arch == "densenet121":
            m = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
            self.backbone = m.features
            n = m.classifier.in_features
            self._post = nn.ReLU()
        elif arch == "resnet50":
            m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
            self.backbone = nn.Sequential(*list(m.children())[:-2])
            n = m.fc.in_features
            self._post = nn.Identity()
        elif arch == "efficientnet_b0":
            m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
            self.backbone = m.features
            n = m.classifier[1].in_features
            self._post = nn.Identity()
        elif arch == "convnext_tiny":
            m = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None)
            self.backbone = m.features
            n = m.classifier[2].in_features
            self._post = nn.Sequential(nn.Identity())
            self._norm = m.classifier[0]  # LayerNorm2d
        else:
            raise ValueError(f"unknown arch {arch}")
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(n, num_classes)

    def features(self, x):
        return self._post(self.backbone(x))

    def head(self, f):
        if self.arch == "convnext_tiny":
            f = self._norm(f)
        f = F.adaptive_avg_pool2d(f, 1).flatten(1)
        return self.fc(self.dropout(f))

    def forward(self, x):
        return self.head(self.features(x))


def save_checkpoint(path, model: CXRNet, **meta):
    torch.save({
        "arch": model.arch,
        "classes": CLASSES,
        "image_size": meta.pop("image_size", IMAGE_SIZE),
        "state_dict": model.state_dict(),
        **meta,
    }, path)


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = CXRNet(ckpt["arch"], num_classes=len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt
