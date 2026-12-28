# Author：ZENG,Zhenhua
# Address：Guangzhou Medical University

"""Hierarchical residual scale mixing from Figure 4b."""

import torch
from torch import Tensor, nn
from .common import Conv


class Res2NetTransform(nn.Module):
    """Keep the first split intact and progressively enlarge receptive fields."""

    def __init__(self, channels: int, scale: int = 4):
        super().__init__()
        if scale < 2 or channels % scale:
            raise ValueError("Channels must divide evenly into at least two groups.")
        self.scale = scale
        self.expand = Conv(channels, channels)
        width = channels // scale
        self.branches = nn.ModuleList(Conv(width, width, 3) for _ in range(scale - 1))
        self.project = Conv(channels, channels)

    def forward(self, x: Tensor) -> Tensor:
        """Return the transformed branch; the caller handles the shortcut."""
        groups = self.expand(x).chunk(self.scale, dim=1)
        outputs = [groups[0]]
        for i, conv in enumerate(self.branches, start=1):
            # The first processed group has no preceding convolution.
            source = groups[i] if i == 1 else groups[i] + outputs[-1]
            outputs.append(conv(source))
        return self.project(torch.cat(outputs, dim=1))
