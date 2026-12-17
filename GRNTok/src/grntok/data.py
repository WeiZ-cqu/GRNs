"""ImageNet image-folder loading and explicit model/loss image spaces."""

from pathlib import Path

import torch
from torch import Tensor
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode

from .config import ExperimentConfig


def training_dataset(root: str | Path, config: ExperimentConfig):
    cfg = config.data
    transform = transforms.Compose(
        [
            transforms.Resize(cfg.train_resize, interpolation=InterpolationMode.BICUBIC),
            transforms.RandomCrop(config.model.image_size),
            transforms.RandomHorizontalFlip(cfg.horizontal_flip_probability),
            transforms.ToTensor(),
            transforms.Normalize(cfg.mean, cfg.std),
        ]
    )
    return datasets.ImageFolder(Path(root) / "train", transform=transform)


def reconstruction_transform(config: ExperimentConfig):
    """Preserve the input aspect ratio and crop to the model's image size."""
    size = config.model.image_size
    return transforms.Compose(
        [
            transforms.Resize(size, interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize(config.data.mean, config.data.std),
        ]
    )


def to_rgb(images: Tensor, config: ExperimentConfig) -> Tensor:
    mean = images.new_tensor(config.data.mean)[None, :, None, None]
    std = images.new_tensor(config.data.std)[None, :, None, None]
    return images * std + mean


def to_perceptual(images: Tensor, config: ExperimentConfig) -> Tensor:
    """Convert normalized model tensors to LPIPS/discriminator input space."""
    return 2.0 * to_rgb(images, config) - 1.0


def seed_worker(worker_id: int):
    import random

    import numpy as np

    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)
