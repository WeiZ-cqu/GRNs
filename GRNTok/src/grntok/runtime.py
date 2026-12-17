"""Distributed execution, deterministic seeding, and atomic result files."""

import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist


def initialize_distributed():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    if world_size > 1:
        dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo")
    return device, rank, world_size


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def unwrap(model):
    return model.module if hasattr(model, "module") else model


def write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def append_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, allow_nan=False) + "\n")


def optimizer_to(optimizer, device):
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)


def capture_rng(device):
    state = np.random.get_state()
    result = {
        "python": random.getstate(),
        "numpy": (state[0], torch.from_numpy(state[1].astype(np.int64)), *state[2:]),
        "torch": torch.get_rng_state(),
    }
    if device.type == "cuda":
        result["cuda"] = torch.cuda.get_rng_state(device)
    return result


def restore_rng(state, device):
    random.setstate(state["python"])
    n = state["numpy"]
    np.random.set_state((n[0], n[1].numpy().astype(np.uint32), *n[2:]))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda" and "cuda" in state:
        torch.cuda.set_rng_state(state["cuda"], device)


def load_training_checkpoint(path: str | Path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    # Discard obsolete validation options from legacy training checkpoints.
    config = checkpoint.get("config", {})
    for section in ("data", "training"):
        if section in config:
            config[section] = {
                k: v for k, v in config[section].items() if not k.startswith("validation_")
            }
    return checkpoint


def save_training_checkpoint(
    path,
    model,
    optimizer,
    discriminator,
    discriminator_optimizer,
    config,
    epoch,
    global_step,
    device,
    rank,
    world_size,
    lecam=None,
):
    local_rng = capture_rng(device)
    if world_size > 1:
        rng_states = [None] * world_size if rank == 0 else None
        dist.gather_object(local_rng, rng_states, dst=0)
    else:
        rng_states = [local_rng]
    if rank != 0:
        return
    payload = {
        "format_version": 1,
        "config": config.to_dict(),
        "epoch": epoch,
        "global_step": global_step,
        "model": unwrap(model).state_dict(),
        "optimizer": optimizer.state_dict(),
        "discriminator": unwrap(discriminator).state_dict() if discriminator is not None else None,
        "discriminator_optimizer": discriminator_optimizer.state_dict()
        if discriminator_optimizer is not None
        else None,
        "lecam": lecam.state_dict() if lecam is not None else None,
        "rng_states": rng_states,
        "world_size": world_size,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
