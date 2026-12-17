"""Generative-prior architecture, training, data, and sampling settings."""

from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml


@dataclass
class ModelConfig:
    kind: str = "maskgit"
    grid_size: int = 16
    routing_layers: int = 12
    experts: int = 8
    num_classes: int = 1000
    blocks: int = 24
    width: int = 768
    heads: int = 12
    head_blocks: int = 3
    head_width: int = 1024
    repeated_class_tokens: int = 32
    activation_checkpointing: bool = False

    def __post_init__(self):
        if self.kind not in {"maskgit", "bar"}:
            raise ValueError("Only maskgit and bar are supported.")
        if self.width % self.heads or (self.width // self.heads) % 4:
            raise ValueError("The attention head width must be a multiple of four.")
        if self.kind == "bar" and self.heads % 2:
            raise ValueError("BAR target-aware attention requires an even head count.")


@dataclass
class TrainingConfig:
    epochs: int = 800
    global_batch_size: int = 1536
    peak_lr: float = 1e-4
    min_lr: float = 1e-6
    betas: list[float] = field(default_factory=lambda: [0.9, 0.999])
    weight_decay: float = 0.02
    warmup_epochs: int = 5
    class_dropout: float = 0.1
    ema_decay: float | None = 0.9999
    gradient_clip: float = 1.0
    precision: str = "bf16"
    allow_tf32: bool = True
    seed: int = 42
    workers: int = 8
    compile: bool = True
    mask_time_power: float = 1.47
    bar_mask_logit_mean: float = 0.0
    bar_mask_logit_std: float = 0.8
    bar_unmasked_loss_weight: float = 0.1
    order_anneal_start_epoch: int = 200
    order_anneal_end_epoch: int = 300

    def __post_init__(self):
        if self.warmup_epochs < 0:
            raise ValueError("Warm-up epochs must be nonnegative.")
        if not 0 <= self.min_lr <= self.peak_lr:
            raise ValueError("Invalid learning-rate range.")
        if len(self.betas) != 2 or any(not 0 <= x < 1 for x in self.betas):
            raise ValueError("AdamW requires two beta values in [0, 1).")
        if self.precision not in {"bf16", "fp32"}:
            raise ValueError("Supported precision modes are bf16 and fp32.")
        if not 0 <= self.class_dropout < 1 or self.global_batch_size < 1:
            raise ValueError("Invalid class dropout or global batch size.")
        if self.ema_decay is not None and not 0 <= self.ema_decay < 1:
            raise ValueError("Invalid EMA decay.")


@dataclass
class DataConfig:
    image_size: int = 256
    resize_short_side: int | None = None
    interpolation: str = "bicubic"
    crop: str = "center"
    horizontal_flip_codes: bool = False
    mean: list[float] = field(default_factory=lambda: [0.485, 0.456, 0.406])
    std: list[float] = field(default_factory=lambda: [0.229, 0.224, 0.225])


@dataclass
class SamplingConfig:
    cfg_mode: str = "original_adaptive"
    precision: str = "bf16"
    allow_tf32: bool = True
    pad_last_batch: bool = False
    stage_steps: list[int] = field(default_factory=lambda: [31, 21, 64])
    mask_boundaries: list[float] = field(default_factory=lambda: [0.86, 0.30])
    stage_cfg: list[float] = field(default_factory=lambda: [1.0, 3.0, 2.0])
    stage_schedules: list[str] = field(default_factory=lambda: ["arccos", "arccos", "linear"])
    stage_selection: list[str] = field(default_factory=lambda: ["random", "confidence", "random"])
    temperature: float = 1.0
    selection_gumbel: float = 5.5
    adaptive_kl_budget: float = 0.04
    adaptive_cfg_min: float = 1.0
    adaptive_cfg_max: float = 16.0
    adaptive_bisection_steps: int = 12
    baseline_steps: int = 64
    baseline_mask: str = "cosine"
    baseline_cfg_max: float = 3.5
    baseline_cfg_epsilon: float = 0.02
    baseline_gumbel: float = 12.0
    bar_cfg_start: float = 1.0
    bar_cfg_end: float = 4.5
    bar_kv_cache: bool = True
    bar_head_iterations: int = 12

    def __post_init__(self):
        if self.precision not in {"bf16", "fp32"}:
            raise ValueError("Sampling precision must be bf16 or fp32.")
        if self.temperature <= 0 or self.selection_gumbel < 0:
            raise ValueError("Invalid sampling temperature.")
        if self.adaptive_cfg_max < self.adaptive_cfg_min:
            raise ValueError("Invalid adaptive guidance bounds.")

    @property
    def maskgit_steps(self):
        return self.baseline_steps if self.cfg_mode == "baseline" else sum(self.stage_steps)


@dataclass
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)

    def __post_init__(self):
        modes = (
            {"fixed", "original_adaptive", "baseline"}
            if self.model.kind == "maskgit"
            else {"linear"}
        )
        if self.sampling.cfg_mode not in modes:
            raise ValueError(f"CFG mode must be one of {sorted(modes)}.")

    def to_dict(self):
        return asdict(self)


def from_dict(raw: dict) -> ExperimentConfig:
    unexpected = set(raw) - {"model", "training", "data", "sampling"}
    if unexpected:
        raise ValueError(f"Unknown configuration sections: {sorted(unexpected)}")
    return ExperimentConfig(
        ModelConfig(**raw.get("model", {})),
        TrainingConfig(**raw.get("training", {})),
        DataConfig(**raw.get("data", {})),
        SamplingConfig(**raw.get("sampling", {})),
    )


def load_config(path: str | Path) -> ExperimentConfig:
    return from_dict(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
