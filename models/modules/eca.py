# Author：ZENG,Zhenhua
# Address：Guangzhou Medical University

"""Efficient channel attention for encoder skip features."""

import math
from torch import nn, Tensor


class ECA(nn.Module):
    """Mix neighboring channel descriptors without a dense bottleneck."""

    def __init__(self, channels: int, kernel_size: int | None = None):
        super().__init__()
        # The conventional gamma=2, b=1 rule yields k=5 for both skip levels.
        candidate = int((math.log2(channels) + 1) / 2)
        k = candidate | 1 if kernel_size is None else kernel_size
        if k < 1 or k % 2 == 0:
            raise ValueError("ECA kernel size must be positive and odd.")
        self.conv = nn.Conv1d(1, 1, k, padding=k // 2, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        """Pool spatially and treat channels as a sequence of length C."""
        descriptor = x.mean((2, 3)).unsqueeze(1)
        weights = self.conv(descriptor).sigmoid().transpose(1, 2).unsqueeze(-1)
        return x * weights
