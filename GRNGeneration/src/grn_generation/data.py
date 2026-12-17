"""Image preprocessing and memory-mapped routing-code caches."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from .config import DataConfig


def preprocessing_config(config=None):
    cfg = config or DataConfig()
    result = {key: getattr(cfg, key) for key in ("image_size", "mean", "std")}
    return {
        "method": "resize_crop",
        "resize_short_side": cfg.resize_short_side or cfg.image_size,
        "interpolation": cfg.interpolation,
        "crop": cfg.crop,
        **result,
    }


PREPROCESSING = preprocessing_config()


def code_dtype(experts):
    return next(
        dtype
        for dtype in (np.uint8, np.uint16, np.uint32, np.uint64)
        if experts - 1 <= np.iinfo(dtype).max
    )


def image_transform(config=None):
    cfg = config or DataConfig()
    crop = transforms.CenterCrop if cfg.crop == "center" else transforms.RandomCrop
    spatial = [
        transforms.Resize(
            cfg.resize_short_side or cfg.image_size,
            interpolation=InterpolationMode(cfg.interpolation),
        ),
        crop(cfg.image_size),
    ]
    return transforms.Compose(
        [
            *spatial,
            transforms.ToTensor(),
            transforms.Normalize(cfg.mean, cfg.std),
        ]
    )


def denormalize(images, config=None):
    cfg = config or DataConfig()
    mean = images.new_tensor(cfg.mean)[None, :, None, None]
    std = images.new_tensor(cfg.std)[None, :, None, None]
    return (images * std + mean).clamp(0, 1)


class RoutingDataset(Dataset):
    def __init__(self, root, split, config):
        self.root, self.split = Path(root), split
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        if self.manifest.get("format") != "grn-generation-cache-v1":
            raise ValueError("Expected a grn-generation-cache-v1 manifest.")
        if self.manifest.get("state") != "complete":
            raise ValueError("The routing cache is incomplete.")
        if self.manifest.get("shape") != [config.model.grid_size**2, config.model.routing_layers]:
            raise ValueError("Cache trajectory shape does not match the model.")
        if self.manifest.get("experts") != config.model.experts:
            raise ValueError("Cache expert count does not match the model.")
        self.record = self.manifest["splits"][split]
        self.length = self.record["length"]
        self.use_flip = split == "train" and config.data.horizontal_flip_codes
        if self.use_flip and not self.record.get("flipped_codes"):
            raise ValueError("Flip augmentation requires a flipped-code array.")
        self.arrays = None

    def __len__(self):
        return self.length

    def _open(self):
        codes = np.load(self.root / self.record["codes"], mmap_mode="r", allow_pickle=False)
        labels = np.load(self.root / self.record["labels"], mmap_mode="r", allow_pickle=False)
        if codes.shape != (self.length, *self.manifest["shape"]) or codes.dtype.kind not in "iu":
            raise ValueError("Invalid code array shape or dtype.")
        if labels.shape != (self.length,) or labels.dtype.kind not in "iu":
            raise ValueError("Invalid label array.")
        flips = None
        if self.use_flip:
            flips = np.load(
                self.root / self.record["flipped_codes"], mmap_mode="r", allow_pickle=False
            )
            if flips.shape != codes.shape or flips.dtype != codes.dtype:
                raise ValueError("Invalid flipped-code array.")
        self.arrays = (codes, labels, flips)

    def __getstate__(self):
        return {**self.__dict__, "arrays": None}

    def __getitem__(self, index):
        if self.arrays is None:
            self._open()
        codes, labels, flips = self.arrays
        if flips is not None and not (torch.rand(1).item() < 0.5):
            codes = flips
        values = np.array(codes[index], dtype=np.int64)
        if values.max() >= self.manifest["experts"]:
            raise ValueError("A cached routing index is out of range.")
        return torch.from_numpy(values), int(labels[index])
