# Author：ZENG,Zhenhua
# Address：Guangzhou Medical University

"""Position and channel self-attention for the deepest encoder features."""

import torch
from torch import Tensor, nn


class PositionAttention(nn.Module):
    """Relate every pixel to every other pixel within a single ROI."""

    def __init__(self, channels: int):
        super().__init__()
        reduced = max(channels // 8, 1)
        self.query_conv = nn.Conv2d(channels, reduced, 1)
        self.key_conv = nn.Conv2d(channels, reduced, 1)
        self.value_conv = nn.Conv2d(channels, channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: Tensor) -> Tensor:
        """Form a B x HW x HW affinity matrix and aggregate value vectors."""
        q = self.query_conv(x).flatten(2).transpose(1, 2)
        k = self.key_conv(x).flatten(2)
        v = self.value_conv(x).flatten(2)
        weights = torch.bmm(q, k).softmax(-1)
        context = torch.bmm(v, weights.transpose(1, 2)).reshape_as(x)
        return x + self.gamma * context


class ChannelAttention(nn.Module):
    """Use global spatial correlations between channels."""

    def __init__(self):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: Tensor) -> Tensor:
        """Reweight channels using DANet's inverted affinity convention."""
        features = x.flatten(2)
        affinity = torch.bmm(features, features.transpose(1, 2))
        # Subtracting from each row maximum favors complementary responses.
        weights = (affinity.amax(-1, keepdim=True) - affinity).softmax(-1)
        context = torch.bmm(weights, features).reshape_as(x)
        return x + self.gamma * context


class DANet(nn.Module):
    """Fuse the two residual attention paths by summation (Figure 5c)."""

    def __init__(self, channels: int):
        super().__init__()
        self.position = PositionAttention(channels)
        self.channel = ChannelAttention()

    def forward(self, x: Tensor) -> Tensor:
        """Return a tensor with the same shape as the bottleneck."""
        return self.position(x) + self.channel(x)
