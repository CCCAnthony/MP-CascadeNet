# Author：ZENG,Zhenhua
# Address：Guangzhou Medical University

"""Check multi-scale predictions and gradients with and without targets."""

import unittest
import torch

from losses import DetectionLoss
from models import RSYOLOv5
from models.modules.rs_block import RSBlock


class DetectorTests(unittest.TestCase):
    """Exercise the baseline and the RS variant."""

    @torch.no_grad()
    def test_shapes(self) -> None:
        """Check the three strides and one analytically decoded anchor."""
        model = RSYOLOv5().eval()
        raw = model(torch.zeros(1, 3, 640, 640))
        self.assertEqual(
            [list(t.shape) for t in raw], [[1, 3, s, s, 6] for s in (80, 40, 20)]
        )
        rows = model.head.decode([torch.zeros_like(t) for t in raw])
        self.assertEqual(rows.shape, (1, 25200, 5))
        torch.testing.assert_close(
            rows[0, 0], torch.tensor([-1.0, -2.5, 9.0, 10.5, 0.25])
        )
        self.assertEqual(sum(isinstance(m, RSBlock) for m in model.modules()), 11)
        self.assertFalse(any(isinstance(m, RSBlock) for m in RSYOLOv5(False).modules()))

    def test_training(self) -> None:
        """Test duplicate assignments, boundary centers and background-only images."""
        model = RSYOLOv5()
        loss_fn = DetectionLoss(model.head)
        labels = torch.tensor(
            [
                [0, 0, 0.0, 0.0, 0.15, 0.2],
                [1, 0, 0.49, 0.52, 0.16, 0.25],
                [1, 0, 0.49, 0.52, 0.16, 0.25],
            ]
        )
        for targets in (labels, torch.empty(0, 6)):
            model.zero_grad(set_to_none=True)
            outputs = model(torch.rand(2, 3, 96, 128))
            loss = loss_fn(outputs, targets)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(
                all(
                    p.grad is not None and torch.isfinite(p.grad).all()
                    for p in model.parameters()
                )
            )
            if len(targets):
                grad = model.head.layers[0].bias.grad.view(3, 6)
                self.assertGreater(grad[:, :4].abs().sum().item(), 0)
