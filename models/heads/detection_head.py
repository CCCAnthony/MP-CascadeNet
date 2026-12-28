# Author：ZENG,Zhenhua
# Address：Guangzhou Medical University

"""Anchor-based single-class prediction at strides 8, 16 and 32."""

import math

import torch
from torch import Tensor, nn


class DetectionHead(nn.Module):
    """Keep raw training logits separate from pixel-space decoding."""

    strides = (8, 16, 32)

    def __init__(self):
        super().__init__()
        # YOLOv5 v6.0 default anchor dimensions in input pixels, not grid units.
        anchors = torch.tensor(
            [
                [(10, 13), (16, 30), (33, 23)],
                [(30, 61), (62, 45), (59, 119)],
                [(116, 90), (156, 198), (373, 326)],
            ],
            dtype=torch.float32,
        )
        self.register_buffer("anchors", anchors)
        self.layers = nn.ModuleList(nn.Conv2d(c, 3 * 6, 1) for c in (128, 256, 512))
        # Apply the v6.0 sparse-object prior at each feature resolution.
        with torch.no_grad():
            for layer, stride in zip(self.layers, self.strides, strict=True):
                bias = layer.bias.view(3, 6)
                bias[:, 4] += math.log(8 / (640 / stride) ** 2)
                bias[:, 5] += math.log(0.6 / (1 - 0.99))

    def forward(self, features: tuple[Tensor, ...]) -> list[Tensor]:
        """Return three B x anchors x H x W x 6 tensors without sigmoid."""
        outputs = []
        for layer, feature in zip(self.layers, features, strict=True):
            b, _, h, w = feature.shape
            raw = layer(feature).reshape(b, 3, 6, h, w)
            outputs.append(raw.permute(0, 1, 3, 4, 2).contiguous())
        return outputs

    def decode(self, outputs: list[Tensor]) -> Tensor:
        """Return B x N x 5 predictions: left, top, right, bottom, confidence."""
        predictions = []
        for raw, stride, anchor in zip(
            outputs, self.strides, self.anchors, strict=True
        ):
            h, w = raw.shape[2:4]
            y, x = torch.meshgrid(
                torch.arange(h, device=raw.device),
                torch.arange(w, device=raw.device),
                indexing="ij",
            )
            grid = torch.stack((x, y), -1)
            p = raw.float().sigmoid()
            center = (2 * p[..., :2] - 0.5 + grid) * stride
            size = (2 * p[..., 2:4]).square() * anchor.view(1, 3, 1, 1, 2)
            # YOLOv5 multiplies objectness by the conditional class probability.
            score = p[..., 4:5] * p[..., 5:6]
            boxes = torch.cat((center - size / 2, center + size / 2, score), -1)
            predictions.append(boxes.flatten(1, 3))
        return torch.cat(predictions, dim=1)
