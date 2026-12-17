"""Train a prior with an exact configured global batch and epoch-boundary resume."""

import argparse
import contextlib
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Subset

from .config import load_config
from .data import RoutingDataset
from .factory import build_model
from .optimization import learning_rate, make_optimizer, training_loss
from .runtime import (
    EMA,
    atomic_json,
    autocast,
    capture_rng,
    configure_numerics,
    distributed_device,
    load_weights,
    restore_rng,
    seed_everything,
)


def accumulation_steps(global_batch, micro_batch, world):
    divisor = micro_batch * world
    if micro_batch < 1 or global_batch % divisor:
        raise ValueError(
            f"Global batch {global_batch} must be divisible by micro batch {micro_batch} "
            f"times world size {world}. Choose a compatible micro batch; the batch is never rounded."
        )
    return global_batch // divisor


@torch.no_grad()
def validate(base, loader, config, device):
    base.eval()
    totals = torch.zeros(2, dtype=torch.float64, device=device)
    for codes, labels in loader:
        codes, labels = codes.to(device), labels.to(device)
        with autocast(device, config.training.precision):
            loss = training_loss(base, base, codes, labels, config, 0, validation=True)
        totals += torch.tensor([float(loss) * len(codes), len(codes)], device=device)
    if dist.is_initialized():
        dist.all_reduce(totals)
    if totals[1] == 0 or not torch.isfinite(totals[0]):
        raise RuntimeError("Validation produced no finite observations.")
    return (totals[0] / totals[1]).item()


def save_checkpoint(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--validation-batch-size", type=int, default=4)
    parser.add_argument("--validation-every", type=int, default=5)
    parser.add_argument("--resume", help="Complete checkpoint from this package.")
    parser.add_argument(
        "--init-weights", help="Load weights only, with a fresh optimizer and schedule."
    )
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument(
        "--max-updates", type=int, help="Stop after the specified number of optimizer updates."
    )
    parser.add_argument("--device")
    args = parser.parse_args()
    if min(args.validation_every, args.validation_batch_size) < 1:
        parser.error("Validation interval and batch size must be positive.")
    if args.resume and args.init_weights:
        parser.error("--resume and --init-weights are mutually exclusive.")
    config = load_config(args.config)
    configure_numerics(config.training.allow_tf32)
    device, rank, world = distributed_device(args.device)
    seed_everything(config.training.seed)
    accumulation = accumulation_steps(
        config.training.global_batch_size, args.micro_batch_size, world
    )
    output = Path(args.output)
    if rank == 0:
        if output.exists() and any(output.iterdir()) and not args.resume:
            raise FileExistsError("Use an empty output directory for a new run.")
        output.mkdir(parents=True, exist_ok=True)
    if world > 1:
        dist.barrier()
    training = RoutingDataset(args.cache, "train", config)
    validation = RoutingDataset(args.cache, "val", config)
    sampler = DistributedSampler(
        training,
        num_replicas=world,
        rank=rank,
        shuffle=True,
        seed=config.training.seed,
        drop_last=True,
    )
    loader = DataLoader(
        training,
        batch_size=args.micro_batch_size,
        sampler=sampler,
        num_workers=config.training.workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
        persistent_workers=False,
    )
    # Strided validation has no duplicated examples on non-divisible splits.
    validation = Subset(validation, range(rank, len(validation), world))
    val_loader = DataLoader(
        validation,
        batch_size=args.validation_batch_size,
        num_workers=config.training.workers,
        pin_memory=device.type == "cuda",
    )
    updates_per_epoch = len(loader) // accumulation
    if updates_per_epoch < 1:
        raise ValueError("The dataset is smaller than one global batch.")
    base = build_model(config).to(device)
    initialization = (
        load_weights(base, args.init_weights) if args.init_weights else {"weights": "random"}
    )
    optimizer = make_optimizer(base, config)
    ema = EMA(base, config.training.ema_decay) if config.training.ema_decay is not None else None
    epoch_start, update, best = 0, 0, float("inf")
    resume_rng = None
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if state.get("format") != "grn-generation-training-v1":
            raise ValueError("Resume requires model, optimizer, and training state.")
        if not state.get("epoch_complete"):
            raise ValueError(
                "A checkpoint from an incomplete epoch cannot resume epoch-based training."
            )
        base.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        if ema is not None:
            ema.shadow = {
                key: value.to(device)
                for key, value in (state.get("ema") or dict(base.named_parameters())).items()
            }
        epoch_start, update, best = state["epoch"], state["update"], state["best_validation_loss"]
        if rank < len(state["rng_by_rank"]):
            resume_rng = state["rng_by_rank"][rank]
        del state
    forward_model = torch.compile(base) if config.training.compile and not args.no_compile else base
    if world > 1:
        forward_model = DistributedDataParallel(
            forward_model, device_ids=[device.index] if device.type == "cuda" else None
        )
    seed_everything(config.training.seed + rank)
    if resume_rng is not None:
        restore_rng(resume_rng)
    if rank == 0:
        atomic_json(output / "config.json", config.to_dict())
        atomic_json(
            output / "runtime.json",
            {
                "world_size": world,
                "micro_batch": args.micro_batch_size,
                "accumulation": accumulation,
                "global_batch": config.training.global_batch_size,
                "updates_per_epoch": updates_per_epoch,
                "train_images": len(training),
                "initialization": initialization,
                "tokenizer_sha256": training.manifest["tokenizer_sha256"],
                "torch_version": str(torch.__version__),
                "device": str(device),
            },
        )
    stop = False
    for epoch in range(epoch_start, config.training.epochs):
        sampler.set_epoch(epoch)
        base.train()
        iterator = iter(loader)
        start = time.monotonic()
        totals = torch.zeros(2, device=device, dtype=torch.float64)
        completed = 0
        for _ in range(updates_per_epoch):
            lr = learning_rate(update, updates_per_epoch, config)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            for micro in range(accumulation):
                codes, labels = next(iterator)
                codes, labels = (
                    codes.to(device, non_blocking=True),
                    labels.to(device, non_blocking=True),
                )
                if torch.any((labels < 0) | (labels >= config.model.num_classes)):
                    raise ValueError("A cached class label is invalid.")
                synchronization = (
                    forward_model.no_sync()
                    if world > 1 and micro < accumulation - 1
                    else contextlib.nullcontext()
                )
                with synchronization:
                    with autocast(device, config.training.precision):
                        loss = training_loss(forward_model, base, codes, labels, config, epoch)
                    if not torch.isfinite(loss):
                        raise RuntimeError("Nonfinite training loss.")
                    (loss / accumulation).backward()
                totals[0] += loss.detach().double() * len(codes)
                totals[1] += len(codes)
            torch.nn.utils.clip_grad_norm_(
                base.parameters(), config.training.gradient_clip, error_if_nonfinite=True
            )
            optimizer.step()
            if ema is not None:
                ema.update(base)
            update += 1
            completed += 1
            if rank == 0 and (update == 1 or update % 20 == 0):
                print(
                    json.dumps(
                        {"epoch": epoch + 1, "update": update, "lr": lr, "loss": loss.item()}
                    ),
                    flush=True,
                )
            if args.max_updates and update >= args.max_updates:
                stop = True
                break
        if world > 1:
            dist.all_reduce(totals)
        row = {
            "epoch": epoch + 1,
            "update": update,
            "training_loss": (totals[0] / totals[1]).item(),
            "seconds": time.monotonic() - start,
            "lr": lr,
        }
        improved = False
        complete = completed == updates_per_epoch
        should_validate = complete and (
            (epoch + 1) % args.validation_every == 0 or epoch + 1 == config.training.epochs
        )
        if should_validate:
            rng = capture_rng()
            seed_everything(config.training.seed + 10000 + rank)
            with ema.apply(base) if ema is not None else contextlib.nullcontext():
                result = validate(base, val_loader, config, device)
            restore_rng(rng)
            row["validation_loss"] = result
            improved = result < best
            best = min(best, result)
        rngs = [None] * world
        if world > 1:
            dist.all_gather_object(rngs, capture_rng())
        else:
            rngs[0] = capture_rng()
        if rank == 0:
            with (output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row) + "\n")
            payload = {
                "format": "grn-generation-training-v1",
                "config": config.to_dict(),
                "model": base.state_dict(),
                "optimizer": optimizer.state_dict(),
                "ema": ema.shadow if ema is not None else None,
                "epoch": epoch + 1,
                "epoch_complete": complete,
                "update": update,
                "updates_per_epoch": updates_per_epoch,
                "best_validation_loss": best,
                "world_size": world,
                "rng_by_rank": rngs,
                "tokenizer_sha256": training.manifest["tokenizer_sha256"],
            }
            save_checkpoint(output / "latest.pt", payload)
            if improved:
                save_checkpoint(output / "best.pt", payload)
            print(json.dumps(row), flush=True)
        if world > 1:
            dist.barrier()
        if stop:
            break
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
