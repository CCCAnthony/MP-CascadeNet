# Author：ZENG,Zhenhua
# Address：Guangzhou Medical University

"""Integration checks for NMS, image coordinates and per-instance masks."""

from unittest.mock import patch
import unittest
import torch
from models import MPCascadeNet
from utils.preprocessing import letterbox


class CascadeTests(unittest.TestCase):
    """Use known boxes to isolate geometry from detector quality."""

    def test_letterbox(self) -> None:
        """Check round-trip coordinates after asymmetric integer padding."""
        padded, info = letterbox(torch.zeros(1, 3, 69, 121), 96)
        self.assertEqual(padded.shape, (1, 3, 96, 96))
        restored = info.restore(torch.tensor([[0.0, 0.0, 96.0, 96.0]]))
        torch.testing.assert_close(restored, torch.tensor([[0.0, 0.0, 121.0, 69.0]]))

    def test_masks(self) -> None:
        """Keep overlaps distinct and discard duplicates and padding boxes."""
        model = MPCascadeNet().eval()
        # 32 x 64 images are padded by 16 pixels on the top and bottom.
        rows = torch.tensor(
            [
                [
                    [-2, 16, 16, 32, 0.9],
                    [0, 16, 16, 32, 0.8],
                    [12, 16, 28, 32, 0.7],
                    [0, 0, 14, 10, 0.95],
                ],
                [[0, 0, 1, 1, 0.01]] * 4,
            ]
        )
        with (
            patch.object(model.detector.head, "decode", return_value=rows),
            patch.object(
                model.segmenter, "forward", return_value=torch.ones(1, 1, 256, 256)
            ) as segment,
        ):
            first, second = model.predict(
                torch.rand(2, 3, 32, 64), image_size=64, roi_batch_size=1
            )
        self.assertEqual(segment.call_count, 2)
        self.assertEqual(first["count"], 2)
        self.assertEqual(first["masks"].shape, (2, 32, 64))
        self.assertEqual(first["masks"].all(0).sum().item(), 64)
        self.assertEqual(first["masks"].sum().item(), 512)
        self.assertEqual(second["masks"].shape, (0, 32, 64))
        self.assertEqual(second["count"], 0)

    def test_real_forward(self) -> None:
        """Run both actual networks with a bounded number of random proposals."""
        model = MPCascadeNet().eval()
        result = model.predict(
            torch.rand(1, 3, 64, 64), image_size=64, confidence=0, max_det=1
        )[0]
        self.assertEqual(result["masks"].shape, (1, 64, 64))
        self.assertEqual(result["labels"].tolist(), [0])
        self.assertEqual(result["masks"].dtype, torch.bool)
