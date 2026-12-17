"""Model, data, loss, and optimization configurations."""

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ModelConfig:
    image_size: int = 256
    patch_size: int = 16
    encoder_depth: int = 12
    projector_depth: int = 1
    decoder_depth: int = 12
    routed_layers: int = 6
    experts: int = 8
    width: int = 768
    attention_heads: int = 12
    ffn_width: int = 3072
    temperature: float = 1.0
    refinement_channels: int = 64
    patch_output_channels: int = 16

    def __post_init__(self):
        if self.image_size % self.patch_size:
            raise ValueError("Image size must be divisible by patch size.")
        if self.width % self.attention_heads or (self.width // self.attention_heads) % 4:
            raise ValueError("The attention head dimension must be divisible by four.")
        if not 1 <= self.routed_layers <= self.decoder_depth:
            raise ValueError("Routed layers must be a nonempty decoder prefix.")
        if self.experts < 1:
            raise ValueError("Expert count must be positive.")
        if self.temperature <= 0:
            raise ValueError("Gumbel--Softmax temperature must be positive.")
        if min(self.encoder_depth, self.projector_depth, self.ffn_width) < 1:
            raise ValueError("Model depths and FFN width must be positive.")

    @property
    def grid_size(self) -> int:
        return self.image_size // self.patch_size

    @property
    def bits_per_patch(self) -> float:
        return self.routed_layers * math.log2(self.experts)

    @property
    def bits_per_image(self) -> float:
        return self.grid_size**2 * self.bits_per_patch


@dataclass(frozen=True)
class DataConfig:
    train_resize: int = 256
    horizontal_flip_probability: float = 0.5
    mean: tuple[float, ...] = (0.485, 0.456, 0.406)
    std: tuple[float, ...] = (0.229, 0.224, 0.225)
    train_images: int = 1281167


@dataclass(frozen=True)
class OptimizerConfig:
    tokenizer_lr: float = 1e-4
    discriminator_lr: float = 1e-4
    tokenizer_betas: tuple[float, float] = (0.9, 0.95)
    discriminator_betas: tuple[float, float] = (0.5, 0.95)
    weight_decay: float = 0.0
    warmup_epochs: int = 5
    cosine_end_epoch: int = 54
    minimum_tokenizer_lr: float = 5e-5


@dataclass(frozen=True)
class LossConfig:
    reconstruction_weight: float = 1.0
    perceptual_weight: float = 1.0
    adversarial_weight: float = 1.0
    mi_weight: float = 0.01
    discriminator_start_epoch: int = 55
    generator_adversarial_start_epoch: int = 58


@dataclass(frozen=True)
class GANConfig:
    """DINO discriminator and adversarial regularization settings."""

    feature_layers: tuple[int, ...] = (2, 5, 8, 11)
    head_kernel_size: int = 9
    normalization_epsilon: float = 1e-6
    discriminator_weight: float = 0.4
    lecam_weight: float = 0.001
    lecam_ema_decay: float = 0.999
    consistency_weight: float = 4.0
    weak_augmentation_probability: float = 0.5
    strong_augmentation_probability: float = 1.0
    weak_cutout_ratio: float = 0.2
    strong_cutout_ratio: float = 0.5
    translation_ratio: float = 0.125
    dino_crop_probability: float = 0.5

    def __post_init__(self):
        if not self.feature_layers or any(i < 0 or i >= 12 for i in self.feature_layers):
            raise ValueError("DINO feature layers must be zero-based indices in [0, 11].")
        if list(self.feature_layers) != sorted(set(self.feature_layers)):
            raise ValueError("Feature layers must be distinct and increasing.")
        if self.head_kernel_size < 1 or self.head_kernel_size % 2 != 1:
            raise ValueError("The discriminator head kernel size must be positive and odd.")
        for value in (
            self.weak_augmentation_probability,
            self.strong_augmentation_probability,
            self.weak_cutout_ratio,
            self.strong_cutout_ratio,
            self.dino_crop_probability,
        ):
            if not 0 <= value <= 1:
                raise ValueError("Augmentation probabilities and cutout ratios must lie in [0, 1].")
        if not 0 <= self.lecam_ema_decay < 1:
            raise ValueError("LeCAM EMA decay must lie in [0, 1).")


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 150
    global_batch_size: int = 624
    precision: str = "bf16"
    seed: int = 42
    workers: int = 8
    log_every: int = 20


@dataclass(frozen=True)
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    gan: GANConfig = field(default_factory=GANConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def __post_init__(self):
        if self.optimizer.cosine_end_epoch <= self.optimizer.warmup_epochs:
            raise ValueError("Cosine decay must end after warm-up.")
        if self.loss.discriminator_start_epoch > self.loss.generator_adversarial_start_epoch:
            raise ValueError("The discriminator must start no later than the adversarial term.")
        if self.training.precision not in {"bf16", "fp32"}:
            raise ValueError("Precision must be bf16 or fp32.")
        if self.data.train_resize < self.model.image_size:
            raise ValueError("Training resize must cover the crop.")
        if self.training.global_batch_size <= 0:
            raise ValueError("Global batch size must be positive.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def from_dict(raw: dict) -> ExperimentConfig:
    sections = {
        "model": ModelConfig,
        "data": DataConfig,
        "optimizer": OptimizerConfig,
        "loss": LossConfig,
        "gan": GANConfig,
        "training": TrainingConfig,
    }
    unknown = set(raw) - set(sections)
    if unknown:
        raise ValueError(f"Unknown configuration sections: {sorted(unknown)}")
    return ExperimentConfig(**{k: cls(**raw.get(k, {})) for k, cls in sections.items()})


def load_config(path: str | Path) -> ExperimentConfig:
    with Path(path).open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError("Configuration must be a mapping.")
    return from_dict(raw)
