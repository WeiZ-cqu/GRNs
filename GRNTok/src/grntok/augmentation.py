"""Differentiable color, translation, and cutout augmentation.

Adapted from the official DiffAugment implementation by Shengyu Zhao et al.
Policy probabilities and weak/strong cutout sizes are configurable. See THIRD_PARTY_NOTICES.md for sources and licenses.
"""

import torch
from torch import Tensor
from torch.nn import functional as F


def color(x: Tensor) -> Tensor:
    shape = (x.shape[0], 1, 1, 1)
    x = x + torch.rand(shape, dtype=x.dtype, device=x.device) - 0.5
    mean = x.mean(1, keepdim=True)
    x = (x - mean) * (2 * torch.rand(shape, dtype=x.dtype, device=x.device)) + mean
    mean = x.mean((1, 2, 3), keepdim=True)
    return (x - mean) * (torch.rand(shape, dtype=x.dtype, device=x.device) + 0.5) + mean


def translate(x: Tensor, ratio: float) -> Tensor:
    batch, _, height, width = x.shape
    shift_y, shift_x = int(height * ratio + 0.5), int(width * ratio + 0.5)
    dy = torch.randint(-shift_y, shift_y + 1, (batch, 1, 1), device=x.device)
    dx = torch.randint(-shift_x, shift_x + 1, (batch, 1, 1), device=x.device)
    b, y, z = torch.meshgrid(
        torch.arange(batch, device=x.device),
        torch.arange(height, device=x.device),
        torch.arange(width, device=x.device),
        indexing="ij",
    )
    y, z = (y + dy + 1).clamp(0, height + 1), (z + dx + 1).clamp(0, width + 1)
    padded = F.pad(x, (1, 1, 1, 1)).permute(0, 2, 3, 1)
    return padded[b, y, z].permute(0, 3, 1, 2)


def cutout(x: Tensor, ratio: float) -> Tensor:
    batch, _, height, width = x.shape
    cut_h, cut_w = int(height * ratio + 0.5), int(width * ratio + 0.5)
    dy = torch.randint(0, height + 1 - cut_h % 2, (batch, 1, 1), device=x.device)
    dx = torch.randint(0, width + 1 - cut_w % 2, (batch, 1, 1), device=x.device)
    b, y, z = torch.meshgrid(
        torch.arange(batch, device=x.device),
        torch.arange(cut_h, device=x.device),
        torch.arange(cut_w, device=x.device),
        indexing="ij",
    )
    y, z = (y + dy - cut_h // 2).clamp(0, height - 1), (z + dx - cut_w // 2).clamp(0, width - 1)
    mask = x.new_ones((batch, height, width))
    mask[b, y, z] = 0
    return x * mask[:, None]


def diff_augment(
    x: Tensor, probability: float, cutout_ratio: float, translation_ratio: float = 0.125
) -> Tensor:
    """Apply each policy independently with the specified probability."""
    if torch.rand(()) <= probability:
        x = color(x)
    if torch.rand(()) <= probability:
        x = translate(x, translation_ratio)
    if torch.rand(()) <= probability:
        x = cutout(x, cutout_ratio)
    return x.contiguous()
