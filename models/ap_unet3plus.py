# Author：ZENG,Zhenhua
# Address：Guangzhou Medical University

"""Adaptive perception UNet3+++ for binary segmentation of particle crops."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from .modules.common import Conv
from .modules.eca import ECA
from .modules.danet import DANet


class FullScaleFusion(nn.Module):
    """Project five resolutions to 64 channels each, then mix all 320."""

    def __init__(self, channels: list[int]):
        super().__init__()
        self.projections = nn.ModuleList(Conv(c, 64, 3, relu=True) for c in channels)
        self.fuse = Conv(320, 320, 3, relu=True)

    def forward(self, sources: list[Tensor], size: tuple[int, int]) -> Tensor:
        """Align all features to the requested decoder resolution."""
        aligned = []
        for source, project in zip(sources, self.projections, strict=True):
            # Explicit target sizes also support odd, rectangular crops.
            if source.shape[-2:] != size:
                if source.size(-2) > size[0]:
                    source = F.adaptive_max_pool2d(source, size)
                else:
                    source = F.interpolate(
                        source, size, mode="bilinear", align_corners=False
                    )
            aligned.append(project(source))
        return self.fuse(torch.cat(aligned, dim=1))


class APUNet3Plus(nn.Module):
    """Five-level encoder with independent ECA and DANet ablation switches."""

    def __init__(self, use_eca: bool = True, use_danet: bool = True):
        super().__init__()
        widths = [64, 128, 256, 512, 1024]
        self.encoder = nn.ModuleList()
        cin = 3
        for width in widths:
            self.encoder.append(
                nn.Sequential(
                    Conv(cin, width, 3, relu=True), Conv(width, width, 3, relu=True)
                )
            )
            cin = width
        self.eca3 = ECA(256) if use_eca else nn.Identity()
        self.eca4 = ECA(512) if use_eca else nn.Identity()
        self.bottleneck = DANet(1024) if use_danet else nn.Identity()

        # D4 receives E1..E5; D3 receives E1..E3, D4, E5; and so on.
        self.decoder = nn.ModuleList(
            FullScaleFusion(widths[:level] + [320] * (4 - level) + [1024])
            for level in (4, 3, 2, 1)
        )
        self.classifier = nn.Conv2d(320, 1, 3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        """Produce B x 1 x H x W logits, leaving sigmoid to inference."""
        if x.ndim != 4 or x.size(1) != 3 or min(x.shape[-2:]) < 16:
            raise ValueError("Expected RGB BCHW crops at least 16 pixels on each side.")
        features = []
        for i, layer in enumerate(self.encoder):
            x = layer(F.max_pool2d(x, 2) if i else x)
            features.append(x)

        # ECA acts only on outgoing skips; the encoder path stays unchanged.
        features[2] = self.eca3(features[2])
        features[3] = self.eca4(features[3])
        features[4] = self.bottleneck(features[4])
        for level, fusion in zip((3, 2, 1, 0), self.decoder, strict=True):
            # Replacing one entry keeps all five scales available to the next node.
            features[level] = fusion(features, features[level].shape[-2:])
        return self.classifier(features[0])
