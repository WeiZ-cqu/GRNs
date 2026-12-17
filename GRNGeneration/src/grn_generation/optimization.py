"""Optimizer parameter groups, learning-rate schedules, and order annealing."""

import math

import torch


def make_optimizer(model, config):
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if config.model.kind == "maskgit":
            exclude = (
                parameter.ndim <= 1 or name.endswith(".bias") or "norm" in name or "embed" in name
            )
        else:
            exclude = (
                parameter.ndim < 2
                or "norm" in name.lower()
                or "ln" in name.lower()
                or "bias" in name
                or "embed" in name.lower()
            )
        (no_decay if exclude else decay).append(parameter)
    groups = [
        {"params": decay, "weight_decay": config.training.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=config.training.peak_lr, betas=tuple(config.training.betas))


def learning_rate(update, updates_per_epoch, config):
    training = config.training
    warm = updates_per_epoch * training.warmup_epochs
    total = updates_per_epoch * training.epochs
    # MaskGIT warm-up uses update + 1; BAR uses update.
    offset = 1 if config.model.kind == "maskgit" else 0
    if update < warm:
        return training.peak_lr * (update + offset) / max(1, warm)
    progress = min(1.0, max(0.0, (update - warm) / max(1, total - warm - offset)))
    return training.min_lr + (training.peak_lr - training.min_lr) * 0.5 * (
        1 + math.cos(math.pi * progress)
    )


def random_order_ratio(epoch, config):
    start, end = config.training.order_anneal_start_epoch, config.training.order_anneal_end_epoch
    if end <= start:
        raise ValueError("Order annealing requires an increasing epoch interval.")
    return min(1.0, max(0.0, (end - epoch) / (end - start)))


def training_loss(model, base, codes, labels, config, epoch, validation=False):
    if config.model.kind == "maskgit":
        return model((codes, labels, None, None))
    dropout = 0.0 if validation else config.training.class_dropout
    condition = base.preprocess_condition(labels, dropout)
    ratio = 0.0 if validation else random_order_ratio(epoch, config)
    orders = base.sample_orders(codes, random_ratio=ratio)
    return model(codes, condition, orders=orders)
