"""Distributed utilities and backward-compatible GRN checkpoint loading."""

import json
import os
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from .config import from_dict, model_config_from_hparams
from .model import GRN


def initialize(device_name="auto"):
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type == "cuda":
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", device.index or 0)))
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    return device, rank, world


def autocast(device, precision):
    return (
        torch.autocast(device.type, dtype=torch.bfloat16) if precision == "bf16" else nullcontext()
    )


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def capture_rng(device):
    n = np.random.get_state()
    state = {
        "python": random.getstate(),
        "numpy": (n[0], torch.tensor(n[1].astype(np.int64)), *n[2:]),
        "torch": torch.get_rng_state(),
    }
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def restore_rng(state, device):
    random.setstate(state["python"])
    n = state["numpy"]
    np.random.set_state((n[0], n[1].numpy().astype(np.uint32), *n[2:]))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def read_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def load_model(path, weights="ema", device="cpu", model_config=None):
    """Read H or structured configuration files with exact checkpoint tensor keys."""
    saved = read_checkpoint(path)
    if model_config is not None:
        cfg = model_config
    elif "config" in saved:
        cfg = from_dict({"model": saved["config"]["model"]}).model
    elif "H" in saved:
        cfg = model_config_from_hparams(saved["H"])
    else:
        raise ValueError("Checkpoint must contain its original H or structured config")
    if weights not in saved:
        raise ValueError(f"Checkpoint contains no {weights} weights")
    model = GRN(cfg.namespace())
    model.load_state_dict(saved[weights], strict=True)
    model.to(device).to(memory_format=torch.channels_last).eval()
    metadata = {
        "epoch": saved.get("epoch"),
        "step": saved.get("step"),
        "weights": weights,
        "configuration_format": "structured" if "config" in saved else "H",
    }
    return model, cfg, metadata


def save_checkpoint(path, model, ema, optimizer, cfg, epoch, step, guard, device, rank, world):
    local = capture_rng(device)
    states = [None] * world if rank == 0 else None
    if world > 1:
        dist.gather_object(local, states, dst=0)
    else:
        states = [local]
    if rank == 0:
        value = {
            "model": model.state_dict(),
            "ema": ema.state_dict(),
            "opt": optimizer.state_dict(),
            "H": cfg.model.__dict__,
            "config": cfg.to_dict(),
            "epoch": epoch,
            "step": step,
            "guard": guard,
            "rng_states": states,
            "world_size": world,
            "format_version": 1,
        }
        path = Path(path)
        temporary = path.with_suffix(".tmp")
        torch.save(value, temporary)
        temporary.replace(path)


def finish():
    if dist.is_initialized():
        dist.destroy_process_group()
