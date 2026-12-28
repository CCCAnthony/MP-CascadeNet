# Author：ZENG,Zhenhua
# Address：Guangzhou Medical University

"""Report parameter counts and verify the two expected output geometries."""

import argparse
import torch
from torch import nn
from models import MPCascadeNet, RSYOLOv5


def count_parameters(module: nn.Module) -> int:
    """Count learnable elements, excluding buffers such as anchor sizes."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


@torch.inference_mode()
def main() -> None:
    """Run a weight-free structural check on CPU or CUDA."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    model = MPCascadeNet().to(args.device).eval()
    for name, part in [
        ("YOLOv5s baseline", RSYOLOv5(False)),
        ("RS-YOLOv5", model.detector),
        ("AP-UNet3+++", model.segmenter),
        ("MP-CascadeNet", model),
    ]:
        print(f"{name:20} {count_parameters(part):,} parameters")
    for name, part in model.named_children():
        for layer, block in part.named_children():
            print(f"  {name}.{layer}: {count_parameters(block):,}")
    raw = model.detector(torch.zeros(1, 3, 640, 640, device=args.device))
    mask = model.segmenter(torch.zeros(1, 3, 256, 256, device=args.device))
    print("Detection:", [tuple(t.shape) for t in raw])
    print("Mask logits:", tuple(mask.shape))


if __name__ == "__main__":
    main()
