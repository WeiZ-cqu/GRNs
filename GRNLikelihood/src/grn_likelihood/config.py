"""Model, dataset, and optimization configurations."""

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from types import SimpleNamespace

import yaml


@dataclass
class ModelConfig:
    res: int = 32
    channels: int = 1
    bits: int = 8
    crop: int = 2
    lik: str = "bern"
    width: int = 128
    widths: str = ""
    min_mid: int = 0
    bottleneck: float = 0.25
    enc: str = "32x4,32d2,16x8,16d2,8x8,8d2,4x3,4d4,1x2"
    dec: str = "1x2,4m1,4x4,8m4,8x24,16m8,16x32,32m16,32x6"
    K: int = 64
    n_mix: int = 10
    code_std: float = 1.0
    unimix: float = 0.01
    ucap: float = 2.0
    ckpt_res: int = 0

    def namespace(self):
        return SimpleNamespace(**asdict(self))


@dataclass
class TrainingConfig:
    epochs: int = 300
    global_batch_size: int = 64
    optimizer: str = "adamax"
    learning_rate: float = 0.001
    betas: list[float] = field(default_factory=lambda: [0.9, 0.999])
    weight_decay: float = 0.0
    gradient_clip: float | None = None
    warmup_updates: int = 2000
    lr_floor_ratio: float = 0.1
    ema_decay: float = 0.9998
    skip_multiplier: float = 5.0
    skip_absolute: float = 1e9
    skip_min_accepted: int = 500
    gradient_ema_decay: float = 0.99
    gradient_ema_start: int = 50
    precision: str = "bf16"
    compile: bool = True
    compile_mode: str = "reduce-overhead"
    seed: int = 0
    log_every: int = 500
    bucket_mb: float = 25.0
    recovery_skip_fraction: float = 0.8


@dataclass
class DataConfig:
    dataset: str = "mnist"
    train_images: int = 60000
    horizontal_flip: float = 0.0


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)

    def to_dict(self):
        return asdict(self)


def _section(kind, values):
    unknown = set(values) - {f.name for f in fields(kind)}
    if unknown:
        raise ValueError(f"Unknown {kind.__name__} keys: {sorted(unknown)}")
    return kind(**values)


def from_dict(raw):
    if set(raw) - {"model", "training", "data"}:
        raise ValueError("Unknown top-level configuration keys")
    cfg = Config(
        **{
            k: _section(t, raw.get(k, {}))
            for k, t in [
                ("model", ModelConfig),
                ("training", TrainingConfig),
                ("data", DataConfig),
            ]
        }
    )
    m, t, d = cfg.model, cfg.training, cfg.data
    if not isinstance(d.dataset, str) or not d.dataset.strip():
        raise ValueError("Dataset name must be a nonempty string")
    if (m.lik == "bern") != (m.channels == 1):
        raise ValueError("Bernoulli uses one channel; DMoL uses RGB")
    if t.optimizer not in {"adamax", "adamw"} or min(t.epochs, t.global_batch_size) < 1:
        raise ValueError("Invalid optimizer or training budget")
    if t.precision not in {"bf16", "fp32"}:
        raise ValueError("Precision must be bf16 or fp32")
    if d.train_images < 1:
        raise ValueError("Training image count must be positive")
    if not 0 <= d.horizontal_flip <= 1:
        raise ValueError("Horizontal-flip probability must lie in [0, 1]")
    return cfg


def load_config(path):
    return from_dict(yaml.safe_load(Path(path).read_text()))


def model_config_from_hparams(values):
    """Accept existing H/model/ema checkpoints without renaming tensor keys."""
    h = vars(values) if isinstance(values, SimpleNamespace) else dict(values)
    # H-format checkpoints use RGB defaults for omitted observation fields.
    for key, value in {"lik": "dmol", "channels": 3, "crop": 0}.items():
        h.setdefault(key, value)
    keys = {f.name for f in fields(ModelConfig)}
    return ModelConfig(**{k: v for k, v in h.items() if k in keys})
