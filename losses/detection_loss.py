# Author：ZENG,Zhenhua
# Address：Guangzhou Medical University

"""Single-class YOLOv5-style training with ratio matching and CIoU."""

import math
import torch
from torch import Tensor, nn
from torch.nn import functional as F


def complete_iou(pred: Tensor, target: Tensor) -> Tensor:
    """Compute aligned CIoU scores for center-width-height pairs in grid units."""
    pc, ps = pred.split(2, dim=1)
    tc, ts = target.split(2, dim=1)
    pl, pr = pc - ps / 2, pc + ps / 2
    tl, tr = tc - ts / 2, tc + ts / 2
    intersection = (torch.minimum(pr, tr) - torch.maximum(pl, tl)).clamp_min(0).prod(1)
    iou = intersection / (ps.prod(1) + ts.prod(1) - intersection + 1e-7)
    diagonal = (torch.maximum(pr, tr) - torch.minimum(pl, tl)).square().sum(1)
    distance = (pc - tc).square().sum(1)
    angle = torch.atan2(ps[:, 0], ps[:, 1]) - torch.atan2(ts[:, 0], ts[:, 1])
    aspect = (4 / math.pi**2) * angle.square()
    alpha = (aspect / (1 - iou + aspect + 1e-7)).detach()
    return iou - distance / (diagonal + 1e-7) - alpha * aspect


class DetectionLoss(nn.Module):
    """Train objectness and localization for the single foreground category."""

    def __init__(self, head: nn.Module):
        super().__init__()
        self.register_buffer("anchors", head.anchors.detach().clone())
        self.strides = head.strides
        self.balance = (4.0, 1.0, 0.4)

    @staticmethod
    def _match(targets: Tensor, anchors: Tensor, h: int, w: int) -> tuple[Tensor, ...]:
        # Ratios reject anchors over four times too large or too small.
        grid = targets[:, 2:] * targets.new_tensor([w, h, w, h])
        ratio = grid[:, None, 2:] / anchors
        t, a = torch.where(torch.maximum(ratio, ratio.reciprocal()).amax(2) < 4)
        center = grid[t, :2]
        # A center near a cell edge is also representable by its neighbor.
        frac = center.frac()
        include = torch.cat(
            (
                torch.ones_like(frac[:, :1], dtype=torch.bool),
                (frac < 0.5) & (center > 1),
                (frac > 0.5) & (center < center.new_tensor([w, h]) - 1),
            ),
            1,
        )
        row, offset = torch.where(include)
        shift = t.new_tensor([[0, 0], [-1, 0], [0, -1], [1, 0], [0, 1]])[offset]
        cell = center[row].floor().long() + shift
        local = torch.cat((center[row] - cell, grid[t[row], 2:]), 1)
        return targets[t[row], 0].long(), a[row], cell[:, 1], cell[:, 0], local

    def forward(self, outputs: list[Tensor], targets: Tensor) -> Tensor:
        """Accept rows [batch_index, 0, cx, cy, width, height] normalized to input."""
        targets = targets.to(device=outputs[0].device, dtype=torch.float32)
        if targets.ndim != 2 or targets.shape[1] != 6:
            raise ValueError("Expected N x 6 labels, including for empty batches.")
        if (
            not torch.isfinite(targets).all()
            or (targets[:, 1] != 0).any()
            or (targets[:, 0].frac() != 0).any()
            or (targets[:, 0] < 0).any()
            or (targets[:, 0] >= outputs[0].size(0)).any()
            or (targets[:, 2:4] < 0).any()
            or (targets[:, 2:4] >= 1).any()
            or (targets[:, 4:] <= 0).any()
            or (targets[:, 4:] > 1).any()
        ):
            raise ValueError("Invalid batch indices, class IDs or normalized boxes.")
        total = targets.new_zeros(())
        for raw, anchor, stride, balance in zip(
            outputs, self.anchors, self.strides, self.balance, strict=True
        ):
            raw = raw.float()
            anchors = anchor.to(raw) / stride
            b, a, y, x, truth = self._match(targets, anchors, *raw.shape[2:4])
            obj = torch.zeros_like(raw[..., 4])
            if b.numel():
                pred = raw[b, a, y, x, :4].sigmoid()
                decoded = torch.cat(
                    (2 * pred[:, :2] - 0.5, (2 * pred[:, 2:]).square() * anchors[a]), 1
                )
                ciou = complete_iou(decoded, truth)
                total = total + 0.05 * (1 - ciou).mean()
                # Keep the strongest label when multiple particles share a slot.
                index = ((b * obj.size(1) + a) * obj.size(2) + y) * obj.size(3) + x
                obj.view(-1).scatter_reduce_(
                    0, index, ciou.detach().clamp(0, 1), reduce="amax"
                )
            total = total + balance * F.binary_cross_entropy_with_logits(
                raw[..., 4], obj
            )
        return total
