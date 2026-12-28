# Author：ZENG,Zhenhua
# Address：Guangzhou Medical University

"""Run MP-CascadeNet on one image using a trained PyTorch state dictionary."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageOps

from models import MPCascadeNet


def load_image(path: Path) -> torch.Tensor:
    """Honor EXIF orientation, convert to RGB, and normalize to [0, 1]."""
    with Image.open(path) as source:
        rgb = ImageOps.exif_transpose(source).convert("RGB")
        pixels = torch.frombuffer(bytearray(rgb.tobytes()), dtype=torch.uint8)
        chw = pixels.view(rgb.height, rgb.width, 3).permute(2, 0, 1)
        return chw.unsqueeze(0).float() / 255


def main() -> None:
    """Write a JSON index and one full-size grayscale PNG per detection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--mask-threshold", type=float, default=0.5)
    parser.add_argument("--roi-batch-size", type=int, default=2)
    args = parser.parse_args()
    model = MPCascadeNet()
    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.to(args.device).eval()
    image = load_image(args.image).to(args.device)
    result = model.predict(
        image,
        confidence=args.confidence,
        iou_threshold=args.iou,
        mask_threshold=args.mask_threshold,
        roi_batch_size=args.roi_batch_size,
    )[0]
    # Create a fresh directory so that older masks cannot contaminate a new run.
    args.output.mkdir(parents=True, exist_ok=False)
    instances = []
    for i, mask in enumerate(result["masks"].cpu()):
        name = f"mask_{i:04d}.png"
        Image.fromarray(mask.numpy().astype("uint8") * 255).save(args.output / name)
        instances.append(
            dict(
                box=result["boxes"][i].tolist(),
                score=result["scores"][i].item(),
                label=0,
                mask=name,
            )
        )
    index = dict(image=args.image.name, count=result["count"], instances=instances)
    (args.output / "instances.json").write_text(
        json.dumps(index, indent=2), encoding="utf-8"
    )
    print(f"Saved {result['count']} instances to {args.output}")


if __name__ == "__main__":
    main()
