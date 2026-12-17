"""Epoch conventions are one-based; internal progress is continuous and zero-based."""

import math

from .config import ExperimentConfig


def tokenizer_learning_rate(progress: float, config: ExperimentConfig) -> float:
    """Linear warm-up followed by cosine decay to a constant learning-rate floor."""
    cfg = config.optimizer
    if progress < 0:
        raise ValueError("Training progress cannot be negative.")
    if progress <= cfg.warmup_epochs:
        return cfg.tokenizer_lr * progress / max(1, cfg.warmup_epochs)
    fraction = min(1.0, (progress - cfg.warmup_epochs) / (cfg.cosine_end_epoch - cfg.warmup_epochs))
    return cfg.minimum_tokenizer_lr + (cfg.tokenizer_lr - cfg.minimum_tokenizer_lr) * 0.5 * (
        1 + math.cos(math.pi * fraction)
    )


def gan_phase(epoch: int, config: ExperimentConfig) -> tuple[bool, bool]:
    if epoch < 1:
        raise ValueError("Epoch numbers start at one.")
    return (
        epoch >= config.loss.discriminator_start_epoch,
        epoch >= config.loss.generator_adversarial_start_epoch,
    )
