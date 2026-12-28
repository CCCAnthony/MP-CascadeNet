# Author：ZENG,Zhenhua
# Address：Guangzhou Medical University

"""Detector-guided per-particle segmentation in original image coordinates."""

from typing import TypedDict

import torch
from torch import nn, Tensor

from utils.box_ops import nms
from utils.mask_ops import segment_boxes
from utils.preprocessing import letterbox
from .ap_unet3plus import APUNet3Plus
from .rs_yolov5 import RSYOLOv5


class Instances(TypedDict):
    """One image's detections with matching binary masks and zero-based labels."""

    boxes: Tensor
    scores: Tensor
    labels: Tensor
    masks: Tensor
    count: int


class MPCascadeNet(nn.Module):
    """Two independently trainable networks with a discrete inference bridge."""

    def __init__(
        self,
        num_classes: int = 1,
        *,
        use_rs: bool = True,
        use_eca: bool = True,
        use_danet: bool = True,
    ):
        super().__init__()
        if num_classes != 1:
            raise ValueError("MP-CascadeNet supports one foreground class.")
        self.detector = RSYOLOv5(use_rs)
        self.segmenter = APUNet3Plus(use_eca, use_danet)

    @torch.inference_mode()
    def forward(
        self,
        images: Tensor,
        *,
        image_size: int = 640,
        confidence: float = 0.25,
        iou_threshold: float = 0.45,
        mask_threshold: float = 0.5,
        max_det: int = 300,
        roi_batch_size: int = 2,
    ) -> list[Instances]:
        """Run inference in eval mode. Train the two child modules separately."""
        if self.training:
            raise RuntimeError(
                "Call eval() for the cascade or train each stage separately."
            )
        if min(max_det, roi_batch_size) < 1 or not all(
            0 <= v <= 1 for v in (confidence, iou_threshold, mask_threshold)
        ):
            raise ValueError("Use positive limits and thresholds between zero and one.")
        padded, transform = letterbox(images, image_size)
        decoded = self.detector.head.decode(self.detector(padded))
        results = []
        for image, rows in zip(images, decoded, strict=True):
            rows = rows[(rows[:, 4] >= confidence) & torch.isfinite(rows).all(dim=1)]
            boxes = transform.restore(rows[:, :4])
            # Boxes entirely inside the padding have zero width or height.
            valid = (boxes[:, 2:] > boxes[:, :2]).all(1)
            boxes, scores = boxes[valid], rows[valid, 4]
            keep = nms(boxes, scores, iou_threshold, max_det)
            boxes, scores = boxes[keep], scores[keep]
            masks = segment_boxes(
                self.segmenter, image, boxes, mask_threshold, roi_batch_size
            )
            results.append(
                Instances(
                    boxes=boxes,
                    scores=scores,
                    labels=torch.zeros_like(scores, dtype=torch.long),
                    masks=masks,
                    count=len(boxes),
                )
            )
        return results

    def predict(self, images: Tensor, **options) -> list[Instances]:
        """Predict instances from normalized RGB images without storing gradients."""
        return self(images, **options)
