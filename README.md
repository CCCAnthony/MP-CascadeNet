# MP-CascadeNet

**English** · [简体中文](readme_CN.md) · [Paper](https://doi.org/10.1016/j.bspc.2024.106399)

**Microplastic Cascade Network for Instance Segmentation**

MP-CascadeNet separates touching microplastic particles in optical micrographs. RS-YOLOv5 locates particles in the full image. Adaptive Perception UNet3+++ then segments one particle per crop. Each particle has its own mask, so overlapping masks can share pixels.

This PyTorch implementation follows [Hao et al., *Biomedical Signal Processing and Control* 95 (2024), 106399](https://doi.org/10.1016/j.bspc.2024.106399). MP-CascadeNet is the name used here for the complete pipeline.

[Quick start](#quick-start) · [Architecture](#architecture) · [Inference](#inference) · [Training](#training-the-two-stages) · [Published examples](#detection-and-segmentation-examples-from-the-paper)

## Quick start

Run the following commands from the repository root with Python 3.11. You can inspect the model and run the tests without a dataset or checkpoint.

```sh
python -m pip install -r requirements.txt
python model_summary.py
python -m unittest discover -s tests -v
```

The model, non-maximum suppression (NMS) and loss functions use PyTorch. The command-line tool also uses Pillow and NumPy. Tests ran on Python 3.11.15 with PyTorch 2.8.0+cu129 and an NVIDIA RTX 5060 Ti. Use `python model_summary.py --device cpu` to run the model check on a CPU.

**Weights and data.** Inference requires a trained checkpoint. This repository includes model definitions, losses, inference code and tests. You will need to supply the dataset, data loaders and training loop to train your own weights.

## Architecture

### Stage 1 · Particle detection and counting

RS-YOLOv5 detects particles at three scales. On the right of Figure 4, the RS block uses Res2Net to extract features at multiple scales and SimAM to weight individual activations. The left panel shows where these blocks fit in the detector.

![RS-YOLOv5 backbone, neck, detection heads and RS block](img/fig4-rs-yolov5.png)

*Figure 4 from [Hao et al. (2024)](https://doi.org/10.1016/j.bspc.2024.106399).*

### Stage 2 · Per-particle segmentation

Each detection yields a 256 × 256 crop. In Figure 5, ECA weights channels along the skip connections. DANet combines spatial and channel attention at the deepest encoder level. The decoder fuses features from five resolutions to predict a mask for the target particle.

![Full-scale skip connections, ECA and DANet in Adaptive Perception UNet3+++](img/fig5-ap-unet3plus.png)

*Figure 5 from [Hao et al. (2024)](https://doi.org/10.1016/j.bspc.2024.106399).*

### Mapping the paper to the code

| Paper | Implementation | Design |
| --- | --- | --- |
| Fig. 4a | `models/rs_yolov5.py` | YOLOv5s v6.0 with depth multiplier 0.33, width multiplier 0.50 and strides 8, 16 and 32 |
| Fig. 4b–e | `models/modules/` | Four Res2Net groups replace each C3 bottleneck. SimAM follows the projection and precedes the optional residual addition. |
| Fig. 5a | `models/ap_unet3plus.py` | Encoder widths of 64, 128, 256, 512 and 1024. Each decoder node combines five 64-channel inputs. |
| Fig. 5b–c | `models/modules/eca.py`, `danet.py` | ECA on E3 and E4 skips. Position and channel attention outputs are summed at E5. |
| Eqs. 1–2 | `losses/segmentation_loss.py` | Positive pixel weight of 1 / ln(1.02 + foreground fraction) |
| Sec. 2.5 | `models/mp_cascadenet.py` | Map boxes to original coordinates, resize crops to 256 × 256 and restore each mask to the original image. |

The paper leaves some implementation details open. This reconstruction uses the following settings.

- The detector uses v6.0 anchors, SiLU and two independent C3 projections. Each RS block splits its hidden channels evenly into four groups and passes the first group through unchanged. Backbone blocks use residual connections. Neck blocks disable them. The SimAM regularization constant is 0.0001.
- Each segmentation encoder level applies two 3 × 3 convolutions with batch normalization and ReLU. The model uses max pooling for downsampling and bilinear interpolation for upsampling. Both ECA kernels have size 5. DANet adds two residual branches at 1024 channels. The model returns binary logits at the highest resolution only.
- Detection training uses anchor ratio matching, neighboring grid cells, CIoU and binary cross-entropy for objectness. Following single-class YOLOv5, the class branch uses its initial prior without a separate multiclass loss. The inference score multiplies objectness by the conditional class probability.
- The baseline and RS detectors have 7,022,326 and 5,595,846 trainable parameters, respectively. Table 4 reports 7,012,822 and 5,411,724. The paper does not specify all internal widths, so the precise cause of this difference remains unknown. The segmenter has 28,277,261 trainable parameters and the full model has 33,873,107. Compatibility with the authors’ checkpoints has not been verified.

## Inference

Supply a trained full-model `state_dict` saved with the default architecture. Choose a new output directory to keep masks from different runs separate.

```sh
python inference.py sample.png --weights mp_cascadenet.pt --output predictions --device cuda
```

The defaults for `--confidence`, `--iou`, `--mask-threshold` and `--roi-batch-size` are 0.25, 0.45, 0.5 and 2, respectively. Tune thresholds on validation data. Reduce the ROI batch size to 1 if GPU memory is limited. The command writes `instances.json` and one full-resolution binary PNG per detection. If no particles are detected, the JSON contains a count of zero and an empty instance list.

```python
import torch
from inference import load_image
from pathlib import Path
from models import MPCascadeNet

model = MPCascadeNet(num_classes=1)
state = torch.load("mp_cascadenet.pt", map_location="cpu", weights_only=True)
model.load_state_dict(state)
model.eval()
images = load_image(Path("sample.png"))
result = model.predict(images, image_size=640, max_det=300)[0]
print(result["count"], result["masks"].shape)
```

Pass a floating-point RGB batch of shape `[B, 3, H, W]` with values in [0, 1]. The images must have the same size and be on the same device as the model. The detector preserves aspect ratio and pads each image to a square whose side is a multiple of 32. The returned list contains one dictionary per image.

| Field | Shape | Meaning |
| --- | --- | --- |
| boxes | [N, 4] | Original pixel coordinates x1, y1, x2, y2. Crop starts round down and exclusive ends round up. |
| scores | [N] | Detection scores in descending order |
| labels | [N] | Single microplastic class with ID 0 |
| masks | [N, H, W] | Independent Boolean masks |
| count | int | Number of detections retained after NMS, including those with empty masks |

NMS can suppress real particles that overlap heavily. Try a higher IoU threshold on validation images and check for duplicate counts. The default limit is 300 instances per image. Memory for full-resolution masks scales with N × H × W.

## Training the two stages

Train the detector and segmenter separately. The cascade uses discrete NMS and cropping and is intended for inference only. The example below checks gradients on synthetic inputs. For training, supply labeled batches and configure an optimizer.

```python
import torch
from models import MPCascadeNet
from losses import DetectionLoss, WeightedSegmentationLoss

model = MPCascadeNet().train()
images = torch.rand(2, 3, 320, 320)
targets = torch.tensor([[0, 0, 0.5, 0.5, 0.10, 0.15]])
criterion = DetectionLoss(model.detector.head)
loss_det = criterion(model.detector(images), targets)
loss_det.backward()

crops = torch.rand(2, 3, 256, 256)
masks = (torch.rand(2, 1, 256, 256) < 0.2).float()
criterion_seg = WeightedSegmentationLoss(foreground_fraction=0.2)
loss_seg = criterion_seg(model.segmenter(crops), masks)
loss_seg.backward()
```

- Detection targets have shape [N, 6]. Each row contains the batch index, class ID 0, center x, center y, width and height. Normalize coordinates to the actual detector input after resizing and padding. For a batch with no objects, pass `torch.empty(0, 6)`.
- Segmentation targets are binary masks of shape [B, 1, H, W]. Label only the target particle in each crop and treat other particles as background. Replace the example foreground fraction with the fraction measured across the training masks. Split by sample or original image before generating crops and augmentations.
- Save the trained model with `torch.save(model.state_dict(), "mp_cascadenet.pt")`. If you trained the stages separately, load their weights into `model.detector` and `model.segmenter` before saving the full model.
- For ablations, use `MPCascadeNet(use_rs=False, use_eca=False, use_danet=False)` or toggle individual components. Use the training configuration when loading weights. The command-line tool enables all three components.

## Detection and segmentation examples from the paper

The following figures show the published experiments from [Hao et al. (2024)](https://doi.org/10.1016/j.bspc.2024.106399). The next section describes the tests run on this implementation.

![RS-YOLOv5 and baseline YOLOv5s detections on four micrographs](img/fig7-detection.png)

*Figure 7. The top row shows RS-YOLOv5 and the bottom row shows the original YOLOv5s. Arrows mark false positives and missed particles.*

![Predicted masks and extracted particles from four segmentation models](img/fig9-segmentation.png)

*Figure 9. Each group shows the original crop, the mask and the extracted particle from left to right. The bottom row shows the method proposed in the paper.*

## Verification

The automated tests cover attention equations, box decoding, backpropagation through both stages, empty labels, ablation switches, rectangular images, NMS, mask restoration and overlapping instances. Additional checks compared SimAM, ECA, PAM and CAM outputs with the supplied reference implementations and verified JSON and PNG export using temporary synthetic weights. These checks verify the implementation. They do not measure accuracy on the study dataset.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for sources and licenses.
