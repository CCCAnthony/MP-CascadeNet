# Author：ZENG,Zhenhua
# Address：Guangzhou Medical University

"""Convolutional building blocks shared by the detector and decoder."""

import torch
from torch import nn, Tensor


class Conv(nn.Sequential):
    """Conv-BN-activation with explicit padding for the even YOLO stem."""

    def __init__(
        self,
        cin: int,
        cout: int,
        kernel: int = 1,
        stride: int = 1,
        padding: int | None = None,
        *,
        relu: bool = False,
    ):
        super().__init__(
            nn.Conv2d(
                cin,
                cout,
                kernel,
                stride,
                kernel // 2 if padding is None else padding,
                bias=False,
            ),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True) if relu else nn.SiLU(inplace=True),
        )


class SPPF(nn.Module):
    """Spatial pyramid with effective pooling windows of 5, 9 and 13."""

    def __init__(self, channels: int):
        super().__init__()
        self.reduce = Conv(channels, channels // 2)
        self.pool = nn.MaxPool2d(5, 1, 2)
        self.fuse = Conv(2 * channels, channels)

    def forward(self, x: Tensor) -> Tensor:
        """Concatenate the unpooled projection and three pooled scales."""
        first = self.reduce(x)
        second = self.pool(first)
        third = self.pool(second)
        return self.fuse(torch.cat((first, second, third, self.pool(third)), 1))
