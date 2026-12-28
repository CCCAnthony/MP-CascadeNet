# Author：ZENG,Zhenhua
# Address：Guangzhou Medical University

"""Numerical checks independent of external vision frameworks."""

import unittest

import torch
from torch.nn import functional as F

from models.modules.simam import SimAM
from models.modules.eca import ECA
from models.modules.danet import PositionAttention, ChannelAttention
from models.modules.rs_block import RSBlock


class AttentionTests(unittest.TestCase):
    """Compare each attention mechanism against its defining equation."""

    def test_simam(self) -> None:
        """Check unbiased spatial variance and degenerate feature maps."""
        x = torch.randn(2, 8, 5, 7)
        var, mean = torch.var_mean(x, (2, 3), keepdim=True)
        expected = x * torch.sigmoid((x - mean).square() / (4 * (var + 1e-4)) + 0.5)
        torch.testing.assert_close(SimAM()(x), expected)
        self.assertTrue(torch.isfinite(SimAM()(x[:, :, :1, :1])).all())

    def test_eca(self) -> None:
        """Check the 1D channel operation using explicit sliding windows."""
        x = torch.randn(2, 256, 4, 7)
        module = ECA(256)
        windows = F.pad(x.mean((2, 3)), (2, 2)).unfold(1, 5, 1)
        response = windows @ module.conv.weight.flatten()
        torch.testing.assert_close(module(x), x * response.sigmoid()[:, :, None, None])

    def test_dual_attention(self) -> None:
        """Use nonzero gains so identity initialization cannot hide errors."""
        x = torch.randn(2, 16, 5, 4)
        pam, cam = PositionAttention(16), ChannelAttention()
        with torch.no_grad():
            pam.gamma.fill_(0.7)
            cam.gamma.fill_(0.3)
        q, k, v = [
            layer(x).flatten(2)
            for layer in (pam.query_conv, pam.key_conv, pam.value_conv)
        ]
        spatial = torch.einsum("bci,bcj->bij", q, k).softmax(-1)
        expected = torch.einsum("bij,bcj->bci", spatial, v).view_as(x)
        torch.testing.assert_close(pam(x), x + 0.7 * expected)
        channel = (-torch.einsum("bchw,bdhw->bcd", x, x)).softmax(-1)
        expected = torch.einsum("bcd,bdhw->bchw", channel, x)
        torch.testing.assert_close(cam(x), x + 0.3 * expected)

    def test_rs(self) -> None:
        """Check the residual path and all hierarchical scale branches."""
        module = RSBlock(32).eval()
        x = torch.randn(2, 32, 9, 11)
        torch.testing.assert_close(module(x), x + module.transform(x))
        module(x).mean().backward()
        self.assertTrue(all(p.grad is not None for p in module.parameters()))
