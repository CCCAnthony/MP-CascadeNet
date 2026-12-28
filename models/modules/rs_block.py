# Author：ZENG,Zhenhua
# Address：Guangzhou Medical University

"""Residual transformations and cross-stage partial fusion for RS-YOLOv5."""

import torch
from torch import Tensor, nn
from .common import Conv
from .res2net import Res2NetTransform
from .simam import SimAM


class RSBlock(nn.Module):
    """Apply SimAM after projection and before the residual addition."""

    def __init__(self, channels: int, shortcut: bool = True):
        super().__init__()
        self.transform = nn.Sequential(Res2NetTransform(channels), SimAM())
        self.shortcut = shortcut

    def forward(self, x: Tensor) -> Tensor:
        """Gate the learned residual while leaving the identity path intact."""
        out = self.transform(x)
        return x + out if self.shortcut else out


class Bottleneck(nn.Module):
    """YOLOv5s baseline for controlled experiments without RS."""

    def __init__(self, channels: int, shortcut: bool):
        super().__init__()
        self.transform = nn.Sequential(
            Conv(channels, channels), Conv(channels, channels, 3)
        )
        self.shortcut = shortcut

    def forward(self, x: Tensor) -> Tensor:
        """Use shortcuts only where enabled in the YOLOv5s configuration."""
        out = self.transform(x)
        return x + out if self.shortcut else out


class C3(nn.Module):
    """Split into transformed and bypass branches, then fuse channels."""

    def __init__(self, cin: int, cout: int, repeats: int, shortcut: bool, use_rs: bool):
        super().__init__()
        hidden = cout // 2
        block = RSBlock if use_rs else Bottleneck
        self.deep = nn.Sequential(
            Conv(cin, hidden), *(block(hidden, shortcut) for _ in range(repeats))
        )
        self.bypass = Conv(cin, hidden)
        self.fuse = Conv(2 * hidden, cout)

    def forward(self, x: Tensor) -> Tensor:
        """Concatenate along channels without changing spatial resolution."""
        return self.fuse(torch.cat([self.deep(x), self.bypass(x)], dim=1))
