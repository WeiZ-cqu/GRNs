"""Reproducible execution, checkpoint loading, and atomic output utilities."""

import contextlib
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def sha256(path):
    result = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def autocast(device, precision):
    return (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if precision == "bf16"
        else contextlib.nullcontext()
    )


def configure_numerics(allow_tf32):
    torch.set_float32_matmul_precision("high" if allow_tf32 else "highest")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32


def distributed_device(requested=None):
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device(
        requested or (f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    )
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", local_rank)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if world > 1 and not dist.is_initialized():
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    return device, rank, world


def load_weights(model, path, weights="auto"):
    """Strictly load a raw state dictionary or a complete training checkpoint.

    A standalone safetensors file is already an explicit weight export. A full
    checkpoint uses EMA in auto mode when available, otherwise model weights.
    """
    path = Path(path)
    tokenizer_hash = None
    if path.is_dir():
        candidates = [path / "model.safetensors", path / "training_state.pt"]
        path = next((p for p in candidates if p.is_file()), path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(path), device="cpu")
        source = "exported"
    else:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if "model" in payload:
            tokenizer_hash = payload.get("tokenizer_sha256")
            state = payload["model"]
            use_ema = weights == "ema" or (weights == "auto" and payload.get("ema") is not None)
            if use_ema:
                if payload.get("ema") is None:
                    raise ValueError("This checkpoint has no EMA state.")
                # Parameter-only EMA dictionaries inherit buffers from the model state.
                state = {**state, **payload["ema"]}
            source = "ema" if use_ema else "model"
        else:
            state, source = payload, "exported"
    model.load_state_dict(state, strict=True)
    return {
        "file": path.name,
        "weights": source,
        "sha256": sha256(path),
        "tokenizer_sha256": tokenizer_hash,
    }


def capture_rng():
    state = {"python": random.getstate(), "torch": torch.get_rng_state()}
    array = np.random.get_state()
    state["numpy"] = [array[0], array[1].tolist(), array[2], array[3], array[4]]
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state()
    return state


def restore_rng(state):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    algorithm, values, position, gaussian, cached = state["numpy"]
    np.random.set_state(
        (algorithm, np.asarray(values, dtype=np.uint32), position, gaussian, cached)
    )
    if "cuda" in state:
        torch.cuda.set_rng_state(state["cuda"])


class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {
            name: value.detach().clone()
            for name, value in model.named_parameters()
            if value.requires_grad
        }

    @torch.no_grad()
    def update(self, model):
        for name, parameter in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].sub_((1 - self.decay) * (self.shadow[name] - parameter))

    @contextlib.contextmanager
    def apply(self, model):
        original = {}
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if name in self.shadow:
                    original[name] = parameter.detach().clone()
                    parameter.copy_(self.shadow[name])
        try:
            yield
        finally:
            with torch.no_grad():
                for name, parameter in model.named_parameters():
                    if name in original:
                        parameter.copy_(original[name])
