"""Classification network builders. Torchvision architectures + a tiny CNN for fast CPU tests."""
from __future__ import annotations

from typing import Callable

import torch
from torch import nn


class TinyCNN(nn.Module):
    """Small 3-block CNN: trains in seconds on CPU; used for smoke tests and tiny datasets."""

    def __init__(self, num_classes: int, dropout: float = 0.0) -> None:
        super().__init__()

        def block(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                                 nn.MaxPool2d(2))

        self.features = nn.Sequential(block(3, 16), block(16, 32), block(32, 64), nn.AdaptiveAvgPool2d(1))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(64, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def _replace_last_linear(model: nn.Module, num_classes: int, dropout: float) -> nn.Module:
    """Generic head replacement: swap the last nn.Linear for a new one with `num_classes` outputs."""
    last_name, last = None, None
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            last_name, last = name, module
    if last is None:
        raise ValueError("Model has no Linear head to replace")
    head = nn.Sequential(nn.Dropout(dropout), nn.Linear(last.in_features, num_classes)) if dropout else nn.Linear(
        last.in_features, num_classes)
    parent = model
    *path, leaf = last_name.split(".")
    for part in path:
        parent = getattr(parent, part)
    setattr(parent, leaf, head)
    model._vp_head_name = last_name  # type: ignore[attr-defined]
    return model


def _torchvision(name: str) -> Callable[..., nn.Module]:
    def build(num_classes: int, pretrained: bool, dropout: float) -> nn.Module:
        import torchvision

        fn = getattr(torchvision.models, name)
        model = fn(weights="DEFAULT" if pretrained else None)
        return _replace_last_linear(model, num_classes, dropout)

    return build


BUILDERS: dict[str, Callable[..., nn.Module]] = {
    "tiny_cnn": lambda num_classes, pretrained, dropout: TinyCNN(num_classes, dropout),
    "resnet18": _torchvision("resnet18"),
    "resnet50": _torchvision("resnet50"),
    "efficientnet_b0": _torchvision("efficientnet_b0"),
    "mobilenet_v3_small": _torchvision("mobilenet_v3_small"),
    "mobilenet_v3_large": _torchvision("mobilenet_v3_large"),
}


def build_classifier(arch: str, num_classes: int, pretrained: bool = False, dropout: float = 0.0,
                     freeze_backbone: bool = False) -> nn.Module:
    if arch not in BUILDERS:
        raise KeyError(f"No builder for architecture '{arch}'")
    model = BUILDERS[arch](num_classes, pretrained, dropout)
    if freeze_backbone:
        head_name = getattr(model, "_vp_head_name", "classifier")
        head_prefix = head_name.split(".")[0]
        for name, param in model.named_parameters():
            param.requires_grad = name.startswith(head_prefix)
    return model
