"""Optimizer, learning-rate schedule, gradient-norm control, and EMA updates."""

import math

import torch


def learning_rate(step, fraction, cfg):
    warmup = min(1.0, (step + 1) / max(1, cfg.warmup_updates))
    cosine = cfg.lr_floor_ratio + (1 - cfg.lr_floor_ratio) * 0.5 * (
        1 + math.cos(math.pi * fraction)
    )
    return cfg.learning_rate * warmup * cosine


def make_optimizer(model, cfg):
    decay, shared = [], []
    for name, parameter in model.named_parameters():
        no_decay = parameter.ndim <= 1 or "z0" in name or name.endswith(("gain", "bias", ".g"))
        (shared if no_decay else decay).append(parameter)
    groups = [
        {"params": decay, "weight_decay": cfg.weight_decay},
        {"params": shared, "weight_decay": 0.0},
    ]
    if cfg.optimizer == "adamax":
        return torch.optim.Adamax(
            groups, lr=cfg.learning_rate, betas=tuple(cfg.betas), foreach=True
        )
    fused = next(model.parameters()).is_cuda
    return torch.optim.AdamW(groups, lr=cfg.learning_rate, betas=tuple(cfg.betas), fused=fused)


def update(model, ema, optimizer, cfg, step, guard):
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip or float("inf"))
    value = float(norm)
    threshold = cfg.skip_absolute
    if guard["accepted"] > cfg.skip_min_accepted and step >= cfg.warmup_updates:
        threshold = min(threshold, cfg.skip_multiplier * guard["norm_ema"])
    accepted = math.isfinite(value) and value < threshold
    if accepted:
        guard["norm_ema"] = (
            cfg.gradient_ema_decay * guard["norm_ema"] + (1 - cfg.gradient_ema_decay) * value
            if guard["accepted"] > cfg.gradient_ema_start
            else value
        )
        guard["accepted"] += 1
        optimizer.step()
        decay = min(cfg.ema_decay, (1 + step) / (10 + step))
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - decay)
    return {"accepted": accepted, "gradient_norm": value, "skip_threshold": threshold}
