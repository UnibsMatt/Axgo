"""Segmentation networks: compact U-Net and torchvision DeepLabV3 (wrapped to return a plain tensor)."""
from __future__ import annotations

from typing import Callable

import torch
import torch.nn.functional as F
from torch import nn


class _DoubleConv(nn.Sequential):
    def __init__(self, cin: int, cout: int) -> None:
        super().__init__(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, num_classes: int, base: int = 16, depth: int = 4) -> None:
        super().__init__()
        chans = [base * 2**i for i in range(depth + 1)]
        self.downs = nn.ModuleList([_DoubleConv(3, chans[0])] + [_DoubleConv(chans[i], chans[i + 1])
                                                                 for i in range(depth)])
        self.ups = nn.ModuleList([nn.ConvTranspose2d(chans[i + 1], chans[i], 2, stride=2) for i in reversed(range(depth))])
        self.dec = nn.ModuleList([_DoubleConv(chans[i] * 2, chans[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(chans[0], num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-2:]
        skips = []
        for i, down in enumerate(self.downs):
            x = down(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for up, dec in zip(self.ups, self.dec):
            x = up(x)
            skip = skips.pop()
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = dec(torch.cat([x, skip], 1))
        out = self.head(x)
        return out if out.shape[-2:] == size else F.interpolate(out, size=size, mode="bilinear", align_corners=False)


class _DeepLabWrapper(nn.Module):
    def __init__(self, net: nn.Module) -> None:
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)["out"]


def _deeplab(name: str) -> Callable[[int, bool], nn.Module]:
    def build(num_classes: int, pretrained: bool) -> nn.Module:
        import torchvision.models.segmentation as seg

        fn = getattr(seg, name)
        if pretrained:
            net = fn(weights=None, weights_backbone="DEFAULT", num_classes=num_classes, aux_loss=False)
        else:
            net = fn(weights=None, weights_backbone=None, num_classes=num_classes, aux_loss=False)
        return _DeepLabWrapper(net)

    return build


BUILDERS: dict[str, Callable[[int, bool], nn.Module]] = {
    "unet": lambda n, pretrained: UNet(n),
    "deeplabv3_mobilenet_v3_large": _deeplab("deeplabv3_mobilenet_v3_large"),
    "deeplabv3_resnet50": _deeplab("deeplabv3_resnet50"),
}


def build_segmenter(arch: str, num_classes: int, pretrained: bool = False) -> nn.Module:
    return BUILDERS[arch](num_classes, pretrained)
