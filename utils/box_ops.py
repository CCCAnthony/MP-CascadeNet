# Author：ZENG,Zhenhua
# Address：Guangzhou Medical University

"""Single-class non-maximum suppression using only torch tensors."""

import torch
from torch import Tensor


def nms(boxes: Tensor, scores: Tensor, iou_threshold: float, max_det: int) -> Tensor:
    """Return descending score indices of retained positive-area XYXY boxes."""
    order = scores.argsort(descending=True)
    area = (boxes[:, 2:] - boxes[:, :2]).prod(dim=1)
    kept = []
    while order.numel() and len(kept) < max_det:
        current = order[:1]
        kept.append(current)
        others = order[1:]
        left_top = torch.maximum(boxes[current, :2], boxes[others, :2])
        right_bottom = torch.minimum(boxes[current, 2:], boxes[others, 2:])
        inter = (right_bottom - left_top).clamp_min(0).prod(dim=1)
        union = area[current] + area[others] - inter
        order = others[inter / union.clamp_min(1e-9) <= iou_threshold]
    return torch.cat(kept) if kept else order[:0]
