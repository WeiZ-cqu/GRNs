"""Memory-mapped uint8 image datasets."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .model import data_to_x


class ImageArray(Dataset):
    def __init__(self, path, cfg, split):
        self.path = Path(path)
        self.images = np.load(self.path, mmap_mode="r", allow_pickle=False)
        shape = (cfg.model.res, cfg.model.res, cfg.model.channels)
        if self.images.dtype != np.uint8 or self.images.shape[1:] != shape:
            raise ValueError(f"Expected uint8 NHWC arrays with image shape {shape}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        return torch.from_numpy(np.array(self.images[index], copy=True)).permute(2, 0, 1)


def model_input(u8, cfg, device, training=False):
    x = data_to_x(cfg.model.namespace(), u8.to(device, non_blocking=True))
    if training and cfg.data.horizontal_flip:
        flip = torch.rand(len(x), device=device) < cfg.data.horizontal_flip
        x = torch.where(flip[:, None, None, None], x.flip(3), x)
    return x.contiguous(memory_format=torch.channels_last)
