"""Load GRNTok weights with a supplied or checkpoint-embedded configuration."""

from pathlib import Path

import torch

from .config import ExperimentConfig, from_dict, load_config
from .model import GRNTok
from .runtime import load_training_checkpoint


def read_weights(
    path: str | Path,
    config: str | Path | ExperimentConfig | None = None,
) -> tuple[dict[str, torch.Tensor], ExperimentConfig, int | None]:
    """Resolve model settings independently of parameter names, shapes, and filenames."""
    if isinstance(config, (str, Path)):
        config = load_config(config)
    checkpoint = load_training_checkpoint(path)
    if config is None:
        if "config" not in checkpoint:
            raise ValueError(
                "A plain state dictionary requires a matching GRNTok configuration. "
                "Pass --config to GRNTok or --tokenizer-config to GRNGeneration."
            )
        config = from_dict(checkpoint["config"])
    return checkpoint.get("model", checkpoint), config, checkpoint.get("epoch")


def load_pretrained(
    path: str | Path,
    device: str | torch.device = "cpu",
    config: str | Path | ExperimentConfig | None = None,
) -> tuple[GRNTok, ExperimentConfig, int | None]:
    """Construct the configured architecture and strictly load the tokenizer weights."""
    state, config, epoch = read_weights(path, config)
    model = GRNTok(config.model)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval().requires_grad_(False), config, epoch
