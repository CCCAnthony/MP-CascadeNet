# Author：ZENG,Zhenhua
# Address：Guangzhou Medical University

"""YOLOv5s v6.0 topology with switchable RS transformations."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .heads.detection_head import DetectionHead
from .modules.common import Conv, SPPF
from .modules.rs_block import C3


class RSYOLOv5(nn.Module):
    """Single-class detector. Set use_rs=False for the original bottlenecks."""

    def __init__(self, use_rs: bool = True):
        super().__init__()

        def stage(cin: int, repeats: int) -> nn.Sequential:
            """Halve spatial resolution and double channels before C3 fusion."""
            return nn.Sequential(
                Conv(cin, 2 * cin, 3, 2), C3(2 * cin, 2 * cin, repeats, True, use_rs)
            )

        # The v6.0 small variant uses depth 0.33 and width 0.50.
        self.stem = Conv(3, 32, 6, 2, 2)
        self.stage2 = stage(32, 1)
        self.stage3 = stage(64, 2)
        self.stage4 = stage(128, 3)
        self.stage5 = nn.Sequential(stage(256, 1), SPPF(512))

        self.reduce5 = Conv(512, 256)
        self.top4 = C3(512, 256, 1, False, use_rs)
        self.reduce4 = Conv(256, 128)
        self.top3 = C3(256, 128, 1, False, use_rs)
        self.down3 = Conv(128, 128, 3, 2)
        self.bottom4 = C3(256, 256, 1, False, use_rs)
        self.down4 = Conv(256, 256, 3, 2)
        self.bottom5 = C3(512, 512, 1, False, use_rs)
        self.head = DetectionHead()

    def forward(self, images: Tensor) -> list[Tensor]:
        """Return raw P3/P4/P5 logits for RGB inputs padded to stride 32."""
        if (
            images.ndim != 4
            or images.size(1) != 3
            or any(s % 32 for s in images.shape[-2:])
        ):
            raise ValueError("Expected BCHW RGB with height and width divisible by 32.")
        c3 = self.stage3(self.stage2(self.stem(images)))
        c4 = self.stage4(c3)
        c5 = self.stage5(c4)

        # Top-down fusion transfers context into fine localization features.
        lateral5 = self.reduce5(c5)
        t4 = self.top4(torch.cat([F.interpolate(lateral5, scale_factor=2), c4], 1))
        lateral4 = self.reduce4(t4)
        p3 = self.top3(torch.cat([F.interpolate(lateral4, scale_factor=2), c3], 1))

        # The bottom-up PAN path reuses both reduced lateral tensors.
        p4 = self.bottom4(torch.cat([self.down3(p3), lateral4], 1))
        p5 = self.bottom5(torch.cat([self.down4(p4), lateral5], 1))
        return self.head((p3, p4, p5))
