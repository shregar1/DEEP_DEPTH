# DEEP_DEPTH: Dense Depth Estimation using DenseNet-UNet

End-to-end deep learning framework for **monocular dense depth estimation** using DenseNet encoders with multi-scale UNet decoders and composite multi-scale losses (SSIM, Edge Gradient Loss, L1 Depth Loss).

---

## Architecture Overview

* **Encoder:** DenseNet backbone (`densenet121`, `densenet161`, `densenet169`, `densenet201`) extracting high-resolution dense spatial feature maps with feature reuse.
* **Decoder:** Multi-stage UNet decoder with lateral skip connections, bottleneck residual blocks, and transposed convolution upsampling.
* **Loss Functions:**
  * **SSIM Loss:** Enforces structural similarity and high-frequency edge alignment.
  * **Edge/Gradient Loss:** Sobel convolution filters in x and y directions penalizing boundary depth discrepancies.
  * **Point-wise L1 Depth Loss:** Absolute depth metric regression across pixels.

---

## Visual Results

| Input Scene (RGB) | Predicted Monocular Depth Map |
| :---: | :---: |
| ![RGB Input](https://user-images.githubusercontent.com/51946452/175292420-27d0465a-6445-46c1-8b85-ebc8d6785723.png) | ![Depth Map](https://user-images.githubusercontent.com/51946452/175292426-3c6ef05f-6a8f-4b99-b1e1-d10d907f7eb1.png) |

---

## Quickstart

### Training
```bash
python src/train.py \
    --dataset-path dataset/nyu_depth_v2_labeled.mat \
    --encoder-arch densenet169 \
    --batch-size 8 \
    --epochs 30 \
    --lr 8e-5
```

### Inference
```bash
python src/test.py \
    --root-dir dataset/test \
    --weights weights/best_model.pth \
    --output-dir outputs/results
```

---

## Tech Stack
* **Framework:** PyTorch, Torchvision, Kornia
* **Algorithms:** DenseNet, UNet, Sobel Operators, Structural Similarity (SSIM)
