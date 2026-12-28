# Author：ZENG,Zhenhua
# Address：Guangzhou Medical University

"""Parameter-free SimAM attention (Yang et al., ICML 2021)."""

import torch
from torch import nn, Tensor


class SimAM(nn.Module):
    """Compute a separate energy-based gate for each neuron."""

    def __init__(self, epsilon: float = 1e-4):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, x: Tensor) -> Tensor:
        """Preserve BCHW shape and avoid division by zero on 1x1 maps."""
        # Accumulate moments in float32 when the input uses mixed precision.
        work = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        delta = (work - work.mean((2, 3), keepdim=True)).square()
        n = max(x.shape[2] * x.shape[3] - 1, 1)
        variance = delta.sum((2, 3), keepdim=True) / n
        gate = (0.5 + delta / (4 * (variance + self.epsilon))).sigmoid()
        return x * gate.to(x.dtype)
