"""Frozen DINO ViT-S/16 features with trainable spectral-normalized heads.

Adapted from CVMI-Lab/Hita, commit e67a55ea80101f5c1855d4fea39553a248ee1c16.
The backbone is registered and frozen; gradients to image inputs are retained.
See THIRD_PARTY_NOTICES.md for attribution and the upstream MIT license.
"""

import math
import random
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils import spectral_norm
from torchvision.transforms import RandomCrop

from .config import GANConfig

DINO_WEIGHTS_URL = (
    "https://dl.fbaipublicfiles.com/dino/dino_deitsmall16_pretrain/dino_deitsmall16_pretrain.pth"
)


class DinoAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(384, 1152)
        self.proj = nn.Linear(384, 384)

    def forward(self, x: Tensor) -> Tensor:
        batch, tokens, channels = x.shape
        qkv = self.qkv(x).reshape(batch, tokens, 3, 6, 64)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        x = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        return self.proj(x.transpose(1, 2).reshape(batch, tokens, channels))


class DinoMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(384, 1536)
        self.fc2 = nn.Linear(1536, 384)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class DinoBlock(nn.Module):
    def __init__(self, epsilon: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(384, eps=epsilon)
        self.norm2 = nn.LayerNorm(384, eps=epsilon)
        self.attn = DinoAttention()
        self.mlp = DinoMLP()

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class DinoPatchEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Conv2d(3, 384, 16, stride=16)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class FrozenDinoFeatures(nn.Module):
    def __init__(self, config: GANConfig):
        super().__init__()
        self.config = config
        self.patch_embed = DinoPatchEmbedding()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 384))
        self.pos_embed = nn.Parameter(torch.zeros(1, 197, 384))
        self.blocks = nn.ModuleList([DinoBlock(config.normalization_epsilon) for _ in range(12)])
        mean, std = torch.tensor((0.485, 0.456, 0.406)), torch.tensor((0.229, 0.224, 0.225))
        self.register_buffer("input_scale", (0.5 / std).reshape(1, 3, 1, 1), persistent=False)
        self.register_buffer(
            "input_shift", ((0.5 - mean) / std).reshape(1, 3, 1, 1), persistent=False
        )
        self.crop = RandomCrop(224)
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):
        super().train(False)
        return self

    def load_pretrained(self, path: str | None = None):
        if path:
            state = torch.load(Path(path), map_location="cpu", weights_only=True)
        else:
            state = torch.hub.load_state_dict_from_url(
                DINO_WEIGHTS_URL, map_location="cpu", weights_only=True
            )
        # Hita features are taken before the final norm; those two arrays are unused.
        state = {k: v.clone() for k, v in state.items() if k not in {"norm.weight", "norm.bias"}}
        for key, value in state.items():
            if key.endswith("attn.qkv.bias"):
                value[384:768].zero_()
        self.load_state_dict(state, strict=True)

    def forward(self, images: Tensor) -> list[Tensor]:
        with torch.autocast(device_type=images.device.type, enabled=False):
            x = images.float() * self.input_scale + self.input_shift
            height, width = x.shape[-2:]
            if (
                height > 224
                and width > 224
                and random.random() <= self.config.dino_crop_probability
            ):
                x = self.crop(x)
            else:
                x = F.interpolate(x, size=(224, 224), mode="area" if height > 224 else "bicubic")
        x = self.patch_embed(x)
        x = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x.float()), dim=1)
        x = x + self.pos_embed
        features = [(x[:, 1:] + x[:, :1]).transpose(1, 2)]
        for layer, block in enumerate(self.blocks):
            x = block(x)
            if layer in self.config.feature_layers:
                features.append((x[:, 1:].float() + x[:, :1].float()).transpose(1, 2))
        return features


def discriminator_block(kernel: int, epsilon: float) -> nn.Module:
    return nn.Sequential(
        spectral_norm(nn.Conv1d(384, 384, kernel, padding=kernel // 2, padding_mode="circular")),
        nn.SyncBatchNorm(384, eps=epsilon),
        nn.LeakyReLU(0.2),
    )


class DiscriminatorResidual(nn.Module):
    def __init__(self, config: GANConfig):
        super().__init__()
        self.block = discriminator_block(config.head_kernel_size, config.normalization_epsilon)

    def forward(self, x: Tensor) -> Tensor:
        return (x + self.block(x)) / math.sqrt(2.0)


class DinoDiscriminator(nn.Module):
    def __init__(
        self, config: GANConfig, pretrained_path: str | None = None, load_pretrained: bool = True
    ):
        super().__init__()
        self.backbone = FrozenDinoFeatures(config)
        if load_pretrained:
            self.backbone.load_pretrained(pretrained_path)
        self.heads = nn.ModuleList(
            [
                nn.Sequential(
                    discriminator_block(1, config.normalization_epsilon),
                    DiscriminatorResidual(config),
                    spectral_norm(nn.Conv1d(384, 1, 1)),
                )
                for _ in range(len(config.feature_layers) + 1)
            ]
        )

    def set_heads_trainable(self, enabled: bool):
        self.heads.requires_grad_(enabled)
        self.backbone.requires_grad_(False)

    def _predict(self, images: Tensor) -> Tensor:
        features = self.backbone(images)
        # The upstream discriminator evaluates its heads in full precision.
        with torch.autocast(device_type=images.device.type, enabled=False):
            return torch.cat(
                [head(value.float()).flatten(1) for head, value in zip(self.heads, features)], dim=1
            )

    def forward(self, images: Tensor, *additional_images: Tensor):
        if additional_images:
            return tuple(self._predict(x) for x in (images, *additional_images))
        return self._predict(images)
