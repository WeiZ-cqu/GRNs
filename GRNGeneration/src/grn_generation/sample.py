"""Generate class-conditional routing codes and optionally decode images."""

import argparse
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .config import load_config
from .data import code_dtype
from .factory import build_model
from .runtime import (
    atomic_json,
    autocast,
    configure_numerics,
    load_weights,
    seed_everything,
    sha256,
)
from .sampling import sample_codes
from .tokenizer import decode_images, load_tokenizer


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--weights", choices=["auto", "model", "ema"], default="auto")
    parser.add_argument("--tokenizer", help="GRNTok checkpoint; omit for codes only.")
    parser.add_argument("--tokenizer-config", help="GRNTok YAML for a tokenizer state dictionary.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--num-images", type=int, default=50000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--class-id", type=int, help="Omit for balanced class cycling.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--cfg-mode",
        choices=["original_adaptive", "fixed", "baseline", "linear"],
        help="Override the configured MaskGIT sampling mode or BAR linear guidance.",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.num_images < 1 or args.batch_size < 1:
        parser.error("Image count and batch size must be positive.")
    config = load_config(args.config)
    if args.cfg_mode:
        config = replace(config, sampling=replace(config.sampling, cfg_mode=args.cfg_mode))
    configure_numerics(config.sampling.allow_tf32)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    seed_everything(args.seed)
    model = build_model(config).to(device).eval()
    weight_info = load_weights(model, args.checkpoint, args.weights)
    tokenizer_hash = sha256(args.tokenizer) if args.tokenizer else None
    tokenizer = (
        load_tokenizer(args.tokenizer, device, args.tokenizer_config) if args.tokenizer else None
    )
    positions, layers = config.model.grid_size**2, config.model.routing_layers
    dtype = code_dtype(config.model.experts)
    codes = np.lib.format.open_memmap(
        output / "codes.npy", mode="w+", dtype=dtype, shape=(args.num_images, positions, layers)
    )
    labels = np.arange(args.num_images, dtype=np.int64) % config.model.num_classes
    if args.class_id is not None:
        if not 0 <= args.class_id < config.model.num_classes:
            parser.error("Class ID is out of range.")
        labels.fill(args.class_id)
    np.save(output / "labels.npy", labels)
    if tokenizer is not None:
        (output / "images").mkdir()
    metadata = {
        "state": "running",
        "config": config.to_dict(),
        "checkpoint": weight_info,
        "num_images": args.num_images,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "class_counts": np.bincount(labels, minlength=config.model.num_classes).tolist(),
        "sampling_precision": config.sampling.precision,
        "torch_version": str(torch.__version__),
        "tokenizer_sha256": tokenizer_hash,
        "steps": config.sampling.maskgit_steps if config.model.kind == "maskgit" else positions,
        "head_iterations_per_position": config.sampling.bar_head_iterations
        if config.model.kind == "bar"
        else None,
    }
    atomic_json(output / "manifest.json", metadata)
    begin = time.monotonic()
    for start in range(0, args.num_images, args.batch_size):
        stop = min(args.num_images, start + args.batch_size)
        seed_everything(args.seed + start)
        batch_labels = labels[start:stop]
        count = len(batch_labels)
        if (
            config.model.kind == "maskgit"
            and config.sampling.pad_last_batch
            and count < args.batch_size
        ):
            # Keep the sampling batch shape constant, then discard all padded outputs.
            batch_labels = np.pad(
                batch_labels, (0, args.batch_size - count), constant_values=batch_labels[0]
            )
        trace = [] if start == 0 else None
        with autocast(device, config.sampling.precision):
            generated = sample_codes(
                model, torch.from_numpy(batch_labels).to(device), config, trace
            )[:count]
        codes[start:stop] = generated.cpu().numpy().astype(dtype)
        if trace is not None:
            if len(batch_labels) > count:
                for entry in trace:
                    entry["masked_components"] = entry["masked_components"][:count]
                    entry["cfg"] = entry["cfg"][:count]
            atomic_json(output / "sampling_trace.json", trace)
        if tokenizer is not None:
            images = decode_images(tokenizer, generated)
            for offset, image in enumerate(images):
                pixels = (image.permute(1, 2, 0) * 255).to(torch.uint8).cpu().numpy()
                Image.fromarray(pixels).save(output / "images" / f"{start + offset:06d}.png")
        print(f"Generated {stop}/{args.num_images}", flush=True)
    codes.flush()
    metadata.update(state="complete", seconds=time.monotonic() - begin)
    atomic_json(output / "manifest.json", metadata)


if __name__ == "__main__":
    main()
