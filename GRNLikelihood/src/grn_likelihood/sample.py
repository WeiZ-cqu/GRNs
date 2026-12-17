"""Unconditional generation from the state-conditioned prior."""

import argparse
from pathlib import Path

import torch
from PIL import Image

from .runtime import autocast, load_model, seed_all, write_json


def save_images(images, destination, start=0, crop=0):
    if crop:
        images = images[..., crop:-crop, crop:-crop]
    values = ((images.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
    values = values.permute(0, 2, 3, 1).cpu().numpy()
    for offset, array in enumerate(values):
        Image.fromarray(array[..., 0] if array.shape[-1] == 1 else array).save(
            destination / f"{start + offset:06d}.png"
        )


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--num-images", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument(
        "--observation-noise",
        action="store_true",
        help="Sample discrete observations instead of displaying component means/probabilities",
    )
    p.add_argument("--weights", choices=["ema", "model"], default="ema")
    p.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if min(args.num_images, args.batch_size, args.temperature) <= 0:
        raise ValueError("Image counts, batch size and temperature must be positive")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Use an empty output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed)
    device = torch.device(args.device)
    model, cfg, metadata = load_model(args.checkpoint, args.weights, device)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    for start in range(0, args.num_images, args.batch_size):
        with autocast(device, args.precision):
            images = model.sample(
                min(args.batch_size, args.num_images - start),
                args.temperature,
                args.observation_noise,
            )
        save_images(images, args.output, start, cfg.crop)
    write_json(
        args.output / "manifest.json",
        {
            "images": args.num_images,
            "temperature": args.temperature,
            "observation_noise": args.observation_noise,
            "observation_bits": 1 if cfg.lik == "bern" else cfg.bits,
            "display": "observation sample"
            if args.observation_noise
            else "selected-component mean / Bernoulli probability",
            "checkpoint": metadata,
            "precision": args.precision,
            "seed": args.seed,
        },
    )


if __name__ == "__main__":
    main()
