# 🥭 Real-Time Mango Ripeness Prediction

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Detection%20%26%20Segmentation-00FFFF.svg)](https://github.com/ultralytics/ultralytics)
[![TensorRT](https://img.shields.io/badge/TensorRT-11.5%20FP16-76B900.svg)](https://developer.nvidia.com/tensorrt)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end, real-time computer vision pipeline for automated mango ripeness classification across four maturity stages (**Unripe**, **Early-Ripe**, **Partially Ripe**, and **Ripe**). The system combines **YOLOv8** instance segmentation, **CLAHE** luminance enhancement, **RL-guided Golden Ratio ($\phi = 1.618$) data augmentation**, a **Swin Transformer** classifier tuned via a **Modified Grey Wolf Optimizer ($\phi$-MGWO)**, and **TensorRT FP16** acceleration for edge deployment at **17.9 FPS** on a 4 GB VRAM GPU.

---

## 📌 Key Highlights

* **Two-Stage Background Removal:** YOLOv8 detection (`99.4% mAP@0.5`) followed by instance segmentation (`99.5% mAP@0.5`) isolates mango pixels from cluttered orchard or conveyor backgrounds.
* **Illumination-Invariant Preprocessing:** CLAHE applied strictly to the luminance (`L`) channel in the CIELAB color space enhances peel texture and color cues under uncontrolled lighting.
* **Dual-Tier Optimization & Golden Ratio ($\phi = 1.618$):**
  * **RL-Guided Augmentation:** A REINFORCE policy agent dynamically selects class-conditioned geometric, photometric, and Golden Ratio quadrant crops ($224 \times 224$).
  * **$\phi$-MGWO Hyperparameter Tuning:** Automatically optimizes learning rate, dropout, weight decay, and batch size using a fixed exploration constant ($a = 1.618$) and uncertainty-weighted leader updates.
* **Edge-Ready Inference:** Mixed-precision TensorRT 11.5 FP16 compilation achieves a **39.53× speedup** over CPU FP32, running end-to-end in **55.75 ms** on an NVIDIA GTX 1650.

---

## 🏗️ System Architecture

```text
Input Image / Video Stream
        │
        ▼
┌────────────────────────────────────┐
│  YOLOv8 Detection & Segmentation   │  (640×640, Background Removal)
└─────────────────┬──────────────────┘
                  │
                  ▼
┌────────────────────────────────────┐
│  CLAHE Enhancement (CIELAB L-Ch.)  │  (Local Contrast & Texture)
└─────────────────┬──────────────────┘
                  │
                  ▼
┌────────────────────────────────────┐      ┌──────────────────────────────────┐
│  RL-Guided Data Augmentation       │      │  φ-MGWO Hyperparameter Tuning    │
│  (Golden Ratio φ=1.618 Sub-Crops)  │      │  (LR, Dropout, Weight Decay, BS) │
└─────────────────┬──────────────────┘      └────────────────┬─────────────────┘
                  │                                          │
                  └────────────────────┬─────────────────────┘
                                       ▼
                     ┌──────────────────────────────────┐
                     │  Swin Transformer Classifier     │  (timm, 4-Class Softmax)
                     └─────────────────┬────────────────┘
                                       │
                                       ▼
           [ Unripe │ Early-Ripe │ Partially Ripe │ Ripe ]
