"""Encode deterministic center crops; optionally encode their horizontal flips."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder

from .config import DataConfig, load_config
from .data import code_dtype, image_transform, preprocessing_config
from .runtime import atomic_json, configure_numerics, sha256
from .tokenizer import load_tokenizer


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imagenet", required=True, help="Directory containing train/ and val/.")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--tokenizer-config", help="GRNTok YAML for a tokenizer state dictionary.")
    parser.add_argument("--config", help="Generation YAML defining image preprocessing.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--with-flips", action="store_true", help="Also encode flipped training images."
    )
    parser.add_argument("--limit", type=int, help="Maximum number of images to encode.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    configure_numerics(True)
    output = Path(args.output)
    tokenizer = load_tokenizer(args.tokenizer, torch.device(args.device), args.tokenizer_config)
    output.mkdir(parents=True, exist_ok=False)
    data_config = (
        load_config(args.config).data
        if args.config
        else DataConfig(
            image_size=tokenizer.config.image_size,
            mean=list(tokenizer.data_config.mean),
            std=list(tokenizer.data_config.std),
        )
    )
    shape = [tokenizer.config.grid_size**2, tokenizer.config.routed_layers]
    experts = tokenizer.config.experts
    dtype = code_dtype(experts)
    manifest = {
        "format": "grn-generation-cache-v1",
        "state": "building",
        "shape": shape,
        "experts": experts,
        "encoding_precision": "fp32 with TF32 enabled",
        "preprocessing": preprocessing_config(data_config),
        "tokenizer_sha256": sha256(args.tokenizer),
        "splits": {},
    }
    atomic_json(output / "manifest.json", manifest)
    class_mapping = None
    for split in ("train", "val"):
        dataset = ImageFolder(Path(args.imagenet) / split, transform=image_transform(data_config))
        if class_mapping is None:
            class_mapping = dataset.class_to_idx
            manifest["class_to_idx"] = class_mapping
        elif class_mapping != dataset.class_to_idx:
            raise ValueError("Train and validation class-to-index mappings differ.")
        if args.limit:
            dataset = Subset(dataset, range(min(args.limit, len(dataset))))
        length = len(dataset)
        record = {"length": length, "codes": f"{split}_codes.npy", "labels": f"{split}_labels.npy"}
        codes = np.lib.format.open_memmap(
            output / record["codes"], mode="w+", dtype=dtype, shape=(length, *shape)
        )
        labels = np.lib.format.open_memmap(
            output / record["labels"], mode="w+", dtype=np.int64, shape=(length,)
        )
        flipped = None
        if args.with_flips and split == "train":
            record["flipped_codes"] = "train_flipped_codes.npy"
            flipped = np.lib.format.open_memmap(
                output / record["flipped_codes"], mode="w+", dtype=dtype, shape=codes.shape
            )
        offset = 0
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            num_workers=args.workers,
            shuffle=False,
            pin_memory=torch.device(args.device).type == "cuda",
        )
        for images, targets in loader:
            images = images.to(args.device)
            stop = offset + len(images)
            codes[offset:stop] = tokenizer.encode(images).cpu().numpy().astype(dtype)
            labels[offset:stop] = targets.numpy()
            if flipped is not None:
                # Encode the flipped image; reversing an existing token grid is not equivalent.
                flipped[offset:stop] = tokenizer.encode(images.flip(-1)).cpu().numpy().astype(dtype)
            offset = stop
            if offset % (args.batch_size * 100) == 0:
                print(f"{split}: {offset}/{length}", flush=True)
        codes.flush()
        labels.flush()
        if flipped is not None:
            flipped.flush()
        manifest["splits"][split] = record
        atomic_json(output / "manifest.json", manifest)
    manifest["state"] = "complete"
    atomic_json(output / "manifest.json", manifest)
    print(f"Completed routing cache: {output}")


if __name__ == "__main__":
    main()
