# Author：ZENG,Zhenhua
# Address：Guangzhou Medical University

"""Full-scale decoding and weighted foreground loss checks."""

import unittest
import math
import torch
from models import APUNet3Plus
from losses import WeightedSegmentationLoss


class SegmenterTests(unittest.TestCase):
    """Verify decoder geometry, ablations and backpropagation."""

    @torch.no_grad()
    def test_shapes(self) -> None:
        """Test the paper input size and rectangular odd-sized crops."""
        for eca, danet in [(True, True), (False, False), (True, False), (False, True)]:
            model = APUNet3Plus(eca, danet).eval()
            h, w = (256, 256) if eca and danet else (35, 49)
            out = model(torch.rand(1, 3, h, w))
            self.assertEqual(out.shape, (1, 1, h, w))
            self.assertTrue(torch.isfinite(out).all())

    def test_training(self) -> None:
        """Compare WCE with equation 1 and propagate it through both paths."""
        loss_fn = WeightedSegmentationLoss(0.2)
        labels = torch.tensor([0.0, 1.0])
        expected = math.log(2) * (1 + 1 / math.log(1.22)) / 2
        self.assertAlmostEqual(
            loss_fn(torch.zeros(2), labels).item(), expected, places=5
        )
        model = APUNet3Plus()
        logits = model(torch.rand(2, 3, 48, 48))
        loss = loss_fn(logits, torch.rand_like(logits) > 0.8)
        loss.backward()
        self.assertTrue(
            all(
                p.grad is not None and torch.isfinite(p.grad).all()
                for p in model.parameters()
            )
        )
