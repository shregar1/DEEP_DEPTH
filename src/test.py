"""Dense Depth Estimation - Inference & Evaluation Pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
import torch

from models.dense_unet import DenseUnet
from testing.tester import Tester


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dense Depth Inference")
    parser.add_argument("--root-dir", type=str, default="dataset/test", help="Test images directory")
    parser.add_argument("--output-dir", type=str, default="outputs/results", help="Directory for output depth maps")
    parser.add_argument("--weights", type=str, required=False, default=None, help="Trained checkpoint path")
    parser.add_argument("--encoder-arch", type=str, default="densenet169", help="Encoder backbone")
    parser.add_argument("--image-size", type=int, default=320, help="Inference resolution")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    cuda_available = torch.cuda.is_available()

    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    model = DenseUnet(encoder_arch=args.encoder_arch, input_channels=3)
    if args.weights and Path(args.weights).exists():
        model.load_state_dict(torch.load(args.weights, map_location=device))

    model = model.to(device)
    tester = Tester(
        device=device,
        CUDA=cuda_available,
        root_dir=args.root_dir,
        output_dir=str(output_path),
        image_size=args.image_size,
        model=model,
    )
    tester.fit()


if __name__ == "__main__":
    main()
