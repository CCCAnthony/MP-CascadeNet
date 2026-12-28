# Author：ZENG,Zhenhua
# Address：Guangzhou Medical University

"""Letterbox transforms with exact integer padding metadata."""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass(frozen=True)
class Letterbox:
    """Record the effective per-axis scales after rounding the image size."""

    left: int
    top: int
    scale_x: float
    scale_y: float
    height: int
    width: int

    def restore(self, boxes: Tensor) -> Tensor:
        """Map XYXY corners to original pixel coordinates and clip padding."""
        offset = boxes.new_tensor([self.left, self.top] * 2)
        scale = boxes.new_tensor([self.scale_x, self.scale_y] * 2)
        limit = boxes.new_tensor([self.width, self.height] * 2)
        return torch.minimum(((boxes - offset) / scale).clamp_min(0), limit)


def letterbox(images: Tensor, size: int) -> tuple[Tensor, Letterbox]:
    """Fit BCHW images into a square without stretching them."""
    if size < 32 or size % 32:
        raise ValueError("Detector size must be a positive multiple of 32.")
    if images.ndim != 4 or images.size(1) != 3 or not images.is_floating_point():
        raise ValueError("Expected a floating point RGB batch in BCHW format.")
    h, w = images.shape[-2:]
    if not min(h, w):
        raise ValueError("Spatial dimensions must be positive.")
    ratio = size / max(h, w)
    rh, rw = max(1, round(h * ratio)), max(1, round(w * ratio))
    top, left = (size - rh) // 2, (size - rw) // 2
    resized = F.interpolate(images, (rh, rw), mode="bilinear", align_corners=False)
    padded = F.pad(
        resized, (left, size - rw - left, top, size - rh - top), value=114 / 255
    )
    return padded, Letterbox(left, top, rw / w, rh / h, h, w)
