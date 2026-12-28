# Author：ZENG,Zhenhua
# Address：Guangzhou Medical University

"""Weighted foreground/background cross entropy from equations 1 and 2."""

import math
import torch
from torch import Tensor, nn
from torch.nn import functional as F


class WeightedSegmentationLoss(nn.Module):
    """Weight positive pixels by their frequency in the training masks."""

    def __init__(self, foreground_fraction: float):
        super().__init__()
        if not 0 < foreground_fraction <= 1:
            raise ValueError("Supply a nonzero foreground fraction in (0, 1].")
        weight = 1 / math.log(1.02 + foreground_fraction)
        self.register_buffer("positive_weight", torch.tensor(weight))

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        """Compute mean WCE on matching B x 1 x H x W logits and binary labels."""
        return F.binary_cross_entropy_with_logits(
            logits, targets.to(logits), pos_weight=self.positive_weight.to(logits)
        )
