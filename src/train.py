"""Dense Depth Estimation - Training Pipeline.

Applies DenseNet-backbone UNet architecture on NYU Depth V2.
Follows SOLID/DRY design with configurable CLI arguments and modular loss functions.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import torch

from models.dense_unet import DenseUnet
from training.trainer import Trainer
from utils.utils import Utils


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dense Depth Estimation Training")
    parser.add_argument("--dataset-path", type=str, default="dataset/nyu_depth_v2_labeled.mat", help="Path to NYU Depth v2 dataset")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory to save training artifacts")
    parser.add_argument("--encoder-arch", type=str, default="densenet169", choices=["densenet121", "densenet161", "densenet169", "densenet201"], help="Encoder backbone")
    parser.add_argument("--image-size", type=int, default=320, help="Square input image resolution")
    parser.add_argument("--batch-size", type=int, default=8, help="Mini-batch size")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=8e-5, help="Learning rate")
    parser.add_argument("--encoder-weights", type=str, default=None, help="Pretrained encoder weights path")
    parser.add_argument("--freeze-encoder", action="store_true", help="Freeze pretrained encoder layers")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    cuda_available = torch.cuda.is_available()

    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    d_encoder_layer_num = {
        "densenet121": 121,
        "densenet161": 161,
        "densenet169": 169,
        "densenet201": 201,
    }

    model = DenseUnet(
        encoder_arch=args.encoder_arch,
        input_channels=3,
        encoder_path=args.encoder_weights,
    )

    if args.freeze_encoder:
        Utils.shut_down_encoder(
            model=model,
            encoder_layer_num=d_encoder_layer_num.get(args.encoder_arch, 169),
            shut_encoder=True,
        )

    model = model.to(device)

    trainer = Trainer(
        device=device,
        CUDA=cuda_available,
        dataset_path=args.dataset_path,
        output_dir=str(output_path),
        image_size=args.image_size,
        batch_size=args.batch_size,
        model=model,
        epochs=args.epochs,
        lr=args.lr,
        best_loss=float("inf"),
    )
    trainer.fit()


if __name__ == "__main__":
    main()
