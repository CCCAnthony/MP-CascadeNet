# Author：ZENG,Zhenhua
# Address：Guangzhou Medical University

"""Crop and restore particle masks without merging overlapping instances."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def segment_boxes(
    model: nn.Module, image: Tensor, boxes: Tensor, threshold: float, batch_size: int
) -> Tensor:
    """Predict ROI masks and paste them into independent original-size planes."""
    h, w = image.shape[-2:]
    masks = torch.zeros((len(boxes), h, w), device=image.device, dtype=torch.bool)
    # Round outwards to retain subpixel particles. The end indices are exclusive.
    coords = torch.cat([boxes[:, :2].floor(), boxes[:, 2:].ceil()], 1).long().tolist()
    for start in range(0, len(coords), batch_size):
        chunk = coords[start : start + batch_size]
        crops = [
            F.interpolate(
                image[None, :, y1:y2, x1:x2],
                (256, 256),
                mode="bilinear",
                align_corners=False,
            )
            for x1, y1, x2, y2 in chunk
        ]
        probabilities = model(torch.cat(crops)).float().sigmoid()
        for j, (x1, y1, x2, y2) in enumerate(chunk):
            # Interpolate probabilities before thresholding to avoid jagged edges.
            resized = F.interpolate(
                probabilities[j : j + 1],
                (y2 - y1, x2 - x1),
                mode="bilinear",
                align_corners=False,
            )
            masks[start + j, y1:y2, x1:x2] = resized[0, 0] >= threshold
    return masks
