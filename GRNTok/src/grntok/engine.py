"""Tokenizer and discriminator optimization steps."""

import torch

from .adversarial import discriminator_objective, generator_objective
from .data import to_perceptual
from .losses import pairwise_mutual_information
from .runtime import unwrap
from .schedule import gan_phase


def train_step(
    model,
    images,
    perceptual,
    optimizer,
    config,
    epoch,
    discriminator=None,
    discriminator_optimizer=None,
    lecam=None,
):
    device = images.device
    d_active, g_active = gan_phase(epoch, config)
    if d_active and any(value is None for value in (discriminator, discriminator_optimizer, lecam)):
        raise ValueError(
            "The adversarial phase requires its discriminator, optimizer, and LeCAM state."
        )
    use_bf16 = device.type == "cuda" and config.training.precision == "bf16"
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        output = model(images)
    real = to_perceptual(images, config)
    fake = to_perceptual(output.reconstruction, config)
    metrics = {}
    if d_active:
        unwrap(discriminator).set_heads_trainable(True)
        discriminator_optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            d_loss, metrics = discriminator_objective(discriminator, real, fake, lecam, config.gan)
        if not torch.isfinite(d_loss):
            raise FloatingPointError("The discriminator objective became nonfinite.")
        d_loss.backward()
        discriminator_optimizer.step()
        discriminator_optimizer.zero_grad(set_to_none=True)
        unwrap(discriminator).set_heads_trainable(False)
        metrics["D_total"] = d_loss.detach()

    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        reconstruction = (output.reconstruction.float() - images.float()).abs().mean()
        lpips = perceptual(fake, real)
        mi = pairwise_mutual_information(output.probabilities)
        adversarial = (
            generator_objective(unwrap(discriminator), fake, config.gan)
            if g_active
            else reconstruction.new_zeros(())
        )
        total = (
            config.loss.reconstruction_weight * reconstruction
            + config.loss.perceptual_weight * lpips
            + config.loss.mi_weight * mi
            + config.loss.adversarial_weight * adversarial
        )
    if not torch.isfinite(total):
        raise FloatingPointError("The tokenizer objective became nonfinite.")
    total.backward()
    optimizer.step()
    metrics.update(
        G_total=total.detach(),
        L1=reconstruction.detach(),
        LPIPS=lpips.detach(),
        MI_nats=mi.detach(),
        G_adversarial=adversarial.detach(),
    )
    return metrics
