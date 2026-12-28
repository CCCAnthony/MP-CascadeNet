# Author：ZENG,Zhenhua
# Address：Guangzhou Medical University

"""Stage-specific training objectives."""

from .detection_loss import DetectionLoss
from .segmentation_loss import WeightedSegmentationLoss

__all__ = ["DetectionLoss", "WeightedSegmentationLoss"]
