# MP-CascadeNet

**简体中文** · [English](README.md)

**Microplastic Cascade Network for Instance Segmentation**

基于 PyTorch 的黏连微塑料两阶段实例分割网络。RS-YOLOv5 先在全图定位颗粒，Adaptive Perception UNet3+++ 再从每个候选框中提取目标颗粒。重叠区域允许同时出现在多个实例掩膜中。

依据 Hao 等人在 *Biomedical Signal Processing and Control* 95 (2024) 106399 发表的[研究](https://doi.org/10.1016/j.bspc.2024.106399)及配套模块资料重建。MP-CascadeNet 是本项目为完整流程采用的名称。项目包含模型、损失、推理和测试，不含论文数据、已训练权重、数据加载器或完整训练器。结构测试不能验证论文精度。

## 快速验证

使用 Python 3.11，在本目录执行。已有适配显卡的 PyTorch 时可直接使用原环境。网络、NMS 和损失仅依赖 PyTorch。命令行图像读写使用 Pillow 和 NumPy。

```sh
python -m pip install -r requirements.txt
python model_summary.py
python -m unittest discover -s tests -v
```

测试环境为 Python 3.11.15、PyTorch 2.8.0+cu129 和 NVIDIA RTX 5060 Ti。使用 CPU 时可运行 `python model_summary.py --device cpu`。查看模型结构和执行测试均无需数据集或权重。

## 网络结构

### 第一阶段 · 颗粒定位与计数

RS-YOLOv5 在三个尺度上检测微塑料。图 4 右侧的 RS 模块先用 Res2Net 提取多尺度特征，再用 SimAM 对每个位置的响应加权。左侧展示了这些模块在检测网络中的位置。

![RS-YOLOv5 的骨干、颈部、检测头与 RS 模块](img/fig4-rs-yolov5.png)

*原论文图 4，见 [Hao 等，2024](https://doi.org/10.1016/j.bspc.2024.106399)。*

### 第二阶段 · 单颗粒掩膜分割

每个检测框对应一张 256 × 256 的裁剪图。图 5 中的 ECA 对跳跃连接中的通道加权，DANet 在编码器最深层融合空间和通道信息。解码器综合五种分辨率的特征，输出该颗粒的掩膜。

![Adaptive Perception UNet3+++ 的全尺度跳跃连接及 ECA、DANet 模块](img/fig5-ap-unet3plus.png)

*原论文图 5，见 [Hao 等，2024](https://doi.org/10.1016/j.bspc.2024.106399)。*

### 论文与代码对照

| 论文位置 | 实现 | 设计 |
| --- | --- | --- |
| 图 4a | `models/rs_yolov5.py` | v6.0 的 YOLOv5s，深度 0.33，宽度 0.50，输出步长 8、16、32 |
| 图 4b–e | `models/modules/` | 所有 C3 内的瓶颈替换为四组 Res2Net 变换，投影后接 SimAM，再按原 C3 配置决定是否加残差 |
| 图 5a | `models/ap_unet3plus.py` | 编码器通道为 64、128、256、512、1024，每级解码聚合五路 64 通道特征 |
| 图 5b–c | `models/modules/eca.py`、`danet.py` | E3、E4 输出的跨层跳跃连接使用 ECA，E5 使用位置与通道注意力求和 |
| 式 1–2 | `losses/segmentation_loss.py` | 正样本权重为 1 / ln(1.02 + 前景像素比例) |
| 第 2.5 节 | `models/mp_cascadenet.py` | 将检测框还原到原图，裁剪并缩放到 256 × 256，预测后逐框回贴 |

论文未提供完整训练工程。复现采用以下约定。

- 检测器采用 v6.0 默认锚框、SiLU 和两路独立投影的 C3。RS 内部先保持隐藏通道数再四等分，第一组直通。骨干使用残差，颈部沿用原配置关闭快捷连接。SimAM 的正则系数为 0.0001。
- 分割编码器每级两次 3 × 3 卷积、批归一化和 ReLU。最大池化下采样，双线性上采样。ECA 卷积核均为 5。DANet 在 1024 通道特征上直接相加两条残差分支。仅输出最高分辨率的二值 logits。
- 训练时检测损失采用锚框宽高比匹配、相邻网格分配、CIoU 和目标置信度 BCE。沿用单类别 YOLOv5 的策略，类别分支使用初始先验，不额外计算多类损失。推理分数为目标概率乘类别概率。
- 检测参数量在本实现中从 7,022,326 降至 5,595,846。原文表 4 为 7,012,822 和 5,411,724。论文未列明 RS 内部各分支宽度等全部细节，无法确认差异的具体来源。分割器含 28,277,261 个参数，完整模型共 33,873,107 个可训练参数。未验证与原作者检查点的兼容性。

## 推理

训练后使用默认配置保存的完整 `state_dict`。输出目录应为新目录，以免混入旧掩膜。

```sh
python inference.py sample.png --weights mp_cascadenet.pt --output predictions --device cuda
```

支持 `--confidence`、`--iou`、`--mask-threshold`、`--roi-batch-size`。默认值依次为 0.25、0.45、0.5、2，可在验证集上调节。显存不足时先将 ROI 批量调为 1。命令写入 `instances.json` 和原始分辨率的二值 PNG。无检测时 JSON 中计数为 0，实例列表为空。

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

输入为同尺寸 RGB 浮点批次 `[B, 3, H, W]`，值域为 [0, 1]。模型和输入需在同一设备。检测前按比例缩放并居中填充，检测器边长须为 32 的倍数。返回列表每项对应一张图。

| 字段 | 格式 | 含义 |
| --- | --- | --- |
| boxes | [N, 4] | 原图像素坐标 x1、y1、x2、y2，裁剪时起点向下取整，终点向上取整且不包含终点 |
| scores | [N] | 降序检测分数 |
| labels | [N] | 单类别微塑料，编号 0 |
| masks | [N, H, W] | 相互独立的布尔掩膜 |
| count | int | NMS 后保留的检测数，含掩膜为空的检测 |

NMS 可能抑制高度重叠的真实颗粒。可结合验证集提高 IoU 阈值，并观察重复计数。密集场景中注意默认每张图片最多保留 300 个实例。全分辨率掩膜占用随 N × H × W 增长。

## 两阶段训练接口

检测和分割分别训练。级联接口包含离散 NMS 与裁剪，仅用于推理。以下代码使用合成输入检查梯度，实际训练时替换为标注批次并配置优化器。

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

- 检测标签为 [N, 6]，每行依次为批内图像索引、类别 0、中心 x、中心 y、宽、高。坐标按实际输入检测器的图像归一化，包含缩放与填充。无目标时传入 `torch.empty(0, 6)`。
- 分割标签为 [B, 1, H, W] 的 0/1 掩膜。每个裁剪框只标注对应实例，同框其他颗粒属于背景。请用训练集统计的前景像素比例替换示例值。切分训练集与验证集时应先按原图或样本分组，再生成裁剪和增强图像。
- 训练完成后用 `torch.save(model.state_dict(), "mp_cascadenet.pt")` 保存。单独训练的子网络可先分别载入 `model.detector` 和 `model.segmenter`，再保存完整权重。
- 消融时设置 `MPCascadeNet(use_rs=False, use_eca=False, use_danet=False)` 或单独切换某一项。载入权重时使用与训练一致的开关，命令行入口默认三项均开启。

## 论文中的检测与分割示例

以下两图均摘自 [Hao 等（2024）](https://doi.org/10.1016/j.bspc.2024.106399)，展示原论文的实验结果。本项目的测试范围见下节。

![RS-YOLOv5 与原始 YOLOv5s 在四组显微图像上的检测对比](img/fig7-detection.png)

*原论文图 7。上排为 RS-YOLOv5，下排为原始 YOLOv5s。箭头标出误检或漏检的例子。*

![同一颗粒在四种分割模型下的预测掩膜与提取结果](img/fig9-segmentation.png)

*原论文图 9。左右两组分别展示一颗微塑料的分割结果。每组从左至右为原图、掩膜和提取出的颗粒，最后一行为论文提出的方法。*

## 验证范围

自动测试覆盖注意力公式、检测解码、检测和分割反向传播、空标签、消融开关、非方形图像、NMS、回贴和重叠实例。另与参考实现对照了 SimAM、ECA、PAM、CAM 的前向输出，并用临时构造的权重检查了命令行的 JSON 与 PNG 输出。测试不需要原始压缩包。

资料来源和许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
