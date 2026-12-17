"""Reconstruct individual images or an image directory with deterministic routes."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .data import reconstruction_transform, to_rgb
from .pretrained import load_pretrained


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", help="Matching GRNTok YAML for a plain state dictionary.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    model, config, _ = load_pretrained(args.checkpoint, args.device, args.config)
    source, target = Path(args.input), Path(args.output)
    target.mkdir(parents=True, exist_ok=True)
    paths = (
        [source]
        if source.is_file()
        else sorted(
            p for p in source.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )
    )
    if not paths:
        raise ValueError("No supported input images found.")
    transform = reconstruction_transform(config)
    if torch.device(args.device).type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    with torch.inference_mode():
        for path in paths:
            relative = Path(path.name) if source.is_file() else path.relative_to(source)
            destination = target / relative.with_suffix(".png")
            if destination.exists():
                raise FileExistsError(f"Output file already exists: {destination}.")
            destination.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(path) as im:
                image = transform(im.convert("RGB")).unsqueeze(0).to(args.device)
            result = model(image)
            rgb = to_rgb(result.reconstruction, config).clamp(0, 1)
            pixels = (rgb[0].permute(1, 2, 0) * 255).to(torch.uint8).cpu().numpy()
            Image.fromarray(pixels).save(destination)
            np.save(destination.with_suffix(".routes.npy"), result.routes[0].cpu().numpy())
            print(destination, flush=True)


if __name__ == "__main__":
    main()
