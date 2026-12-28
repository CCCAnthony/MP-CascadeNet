# Sources and notices

The author header identifies the MP-CascadeNet reconstruction. The original research, architectures and reference implementations are credited below. The accompanying license files reproduce the notices supplied with the respective reference archives.

- Hao et al., *Automatic localization and segmentation of adherent microplastics in optical micrographs based on improved YOLOv5 and adaptive perceptual UNET 3+++*, 2024. DOI 10.1016/j.bspc.2024.106399.
- Ultralytics YOLOv5 v6.0, supplied as yolov5-6.0.zip. The detector configuration, anchors, decoding, initialization and loss design follow this version. See [GPL-3.0](licenses/yolov5-6.0.txt). Retain the applicable GPL terms for derived code when distributing.
- Fu et al., *Dual Attention Network for Scene Segmentation*, CVPR 2019. DANet-master.zip, including the CASIA IVA 2018 attention reference by jliu. See [MIT notices](licenses/DANet-master.txt).
- Wang et al., *ECA-Net: Efficient Channel Attention for Deep Convolutional Neural Networks*, CVPR 2020. ECANet-master.zip. See [MIT notice](licenses/ECANet-master.txt).
- Gao et al., *Res2Net: A New Multi-scale Backbone Architecture*. Res2Net-PretrainedModels-master.zip was consulted for architecture details. This project implements the split order in Figure 4 of Hao et al.
- Yang et al., *SimAM: A Simple, Parameter-Free Attention Module for Convolutional Neural Networks*, ICML 2021. SimAM-master.zip was used for reference and numerical checks.
- Huang et al., *UNet 3+: A Full-Scale Connected UNet for Medical Image Segmentation*, ICASSP 2020. The full-scale decoder was implemented from the published architecture.

No standalone license file was found in the provided Res2Net and SimAM archives. Their source trees and pretrained weights are not bundled.
