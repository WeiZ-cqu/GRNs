"""Hinge adversarial training with LeCAM and weak/strong consistency terms."""

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn import functional as F

from .augmentation import diff_augment
from .config import GANConfig
from .losses import hinge_discriminator_loss, hinge_generator_loss


class LeCAM(nn.Module):
    """Checkpointed moving means of discriminator logits, initialized at zero."""

    def __init__(self, decay: float):
        super().__init__()
        self.decay = decay
        self.register_buffer("real_mean", torch.zeros(()))
        self.register_buffer("fake_mean", torch.zeros(()))

    @torch.no_grad()
    def update(self, real: Tensor, fake: Tensor):
        means = torch.stack((real.float().mean(), fake.float().mean()))
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(means)
            means /= dist.get_world_size()
        self.real_mean.lerp_(means[0], 1.0 - self.decay)
        self.fake_mean.lerp_(means[1], 1.0 - self.decay)

    def forward(self, real: Tensor, fake: Tensor) -> Tensor:
        return (
            F.relu(real - self.fake_mean).square().mean()
            + F.relu(self.real_mean - fake).square().mean()
        )


def augment(images: Tensor, config: GANConfig, strong: bool = False) -> Tensor:
    probability = (
        config.strong_augmentation_probability if strong else config.weak_augmentation_probability
    )
    ratio = config.strong_cutout_ratio if strong else config.weak_cutout_ratio
    return diff_augment(images, probability, ratio, config.translation_ratio)


def discriminator_objective(
    discriminator, real: Tensor, fake: Tensor, lecam: LeCAM, config: GANConfig
):
    # One DDP forward contains all views. Each view retains its own batch statistics.
    real, fake = real.detach(), fake.detach()
    real_logits, fake_logits, strong_real, strong_fake = discriminator(
        augment(real, config),
        augment(fake, config),
        augment(real, config, strong=True),
        augment(fake, config, strong=True),
    )
    lecam.update(real_logits, fake_logits)
    hinge = hinge_discriminator_loss(real_logits, fake_logits)
    regularization = lecam(real_logits, fake_logits)
    consistency = F.mse_loss(
        torch.cat((real_logits, fake_logits)), torch.cat((strong_real, strong_fake))
    )
    loss = (
        config.discriminator_weight * (hinge + config.lecam_weight * regularization)
        + config.consistency_weight * consistency
    )
    return loss, {
        "D_hinge": hinge.detach(),
        "D_LeCAM": regularization.detach(),
        "D_consistency": consistency.detach(),
    }


def generator_objective(discriminator, fake: Tensor, config: GANConfig) -> Tensor:
    return hinge_generator_loss(discriminator(augment(fake, config)))
