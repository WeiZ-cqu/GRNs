"""Train likelihood-based GRNs using the ELBO objective."""

import argparse
import copy
import json
import math
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler

from .config import load_config
from .data import ImageArray, model_input
from .model import GRN, n_dims
from .optimization import learning_rate, make_optimizer, update
from .runtime import (
    autocast,
    finish,
    initialize,
    load_model,
    read_checkpoint,
    restore_rng,
    save_checkpoint,
    seed_all,
    write_json,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--device", default="auto")
    p.add_argument("--micro-batch-size", type=int)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument(
        "--max-updates", type=int, help="Stop after the specified number of optimizer updates"
    )
    p.add_argument(
        "--stop-after-epoch",
        type=int,
        help="Stop at an epoch boundary after saving, without changing the LR horizon",
    )
    group = p.add_mutually_exclusive_group()
    group.add_argument("--resume")
    group.add_argument("--init-weights", help="Model checkpoint; starts a new optimizer")
    args = p.parse_args()
    cfg = load_config(args.config)
    device, rank, world = initialize(args.device)
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    seed_all(cfg.training.seed * 100 + rank)
    if cfg.training.global_batch_size % world:
        raise ValueError("Global batch size must be divisible by world size")
    local_batch = cfg.training.global_batch_size // world
    micro = args.micro_batch_size or local_batch
    if micro < 1 or local_batch % micro:
        raise ValueError("Per-rank global-batch share must be divisible by micro batch size")
    data = ImageArray(args.data / "train.npy", cfg, "train")
    sampler = DistributedSampler(
        data, world, rank, shuffle=True, seed=cfg.training.seed, drop_last=True
    )
    loader = DataLoader(
        data,
        batch_size=local_batch,
        sampler=sampler,
        drop_last=True,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    if not len(loader):
        raise ValueError("Dataset is smaller than the global batch size")
    output_error = [None]
    if rank == 0:
        if args.output.exists() and any(args.output.iterdir()) and not args.resume:
            output_error[0] = "Use an empty output directory or an explicit --resume checkpoint"
        else:
            args.output.mkdir(parents=True, exist_ok=True)
    if world > 1:
        dist.broadcast_object_list(output_error, src=0)
    if output_error[0]:
        raise FileExistsError(output_error[0])
    model = GRN(cfg.model.namespace()).to(device).to(memory_format=torch.channels_last)
    if args.init_weights:
        prior, model_cfg, _ = load_model(args.init_weights)
        model.load_state_dict(prior.state_dict(), strict=True)
        del prior
    ema = copy.deepcopy(model).requires_grad_(False).eval()
    optimizer = make_optimizer(model, cfg.training)
    guard = {"accepted": 0, "norm_ema": 0.0}
    step, first_epoch, saved = 0, 0, None
    if args.resume:
        saved = read_checkpoint(args.resume)
        for key, target in [("model", model), ("ema", ema)]:
            target.load_state_dict(saved[key], strict=True)
        optimizer.load_state_dict(saved["opt"])
        guard, step, first_epoch = saved["guard"], saved["step"], saved["epoch"]
    net = (
        torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            bucket_cap_mb=cfg.training.bucket_mb,
        )
        if world > 1
        else model
    )
    if world > 1 and saved is None:
        # DDP broadcasts rank-zero model parameters after the local EMA was created.
        ema.load_state_dict(model.state_dict(), strict=True)
    compiled = cfg.training.compile and not args.no_compile and device.type == "cuda"
    forward = torch.compile(net, mode=cfg.training.compile_mode) if compiled else net
    if saved is not None:
        if rank < len(saved["rng_states"]):
            restore_rng(saved["rng_states"][rank], device)
        del saved
    if rank == 0:
        write_json(args.output / "config.json", cfg.to_dict())
        write_json(
            args.output / "runtime.json",
            {
                "world_size": world,
                "micro_batch": micro,
                "gradient_accumulation": local_batch // micro,
                "device": str(device),
                "training_images": len(data),
                "partial_training": bool(args.max_updates),
                "compiled": compiled,
                "torch": torch.__version__,
            },
        )
    dimensions = n_dims(cfg.model.namespace())
    window_count, window_skips = guard.get("window_count", 0), guard.get("window_skips", 0)
    for epoch in range(first_epoch, cfg.training.epochs):
        sampler.set_epoch(epoch)
        for iteration, batch in enumerate(loader):
            lr = learning_rate(
                step, (epoch + iteration / len(loader)) / cfg.training.epochs, cfg.training
            )
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            totals = torch.zeros(2, device=device)
            for offset in range(0, len(batch), micro):
                synchronize = offset + micro == len(batch)
                context = nullcontext() if world == 1 or synchronize else net.no_sync()
                with context:
                    x = model_input(batch[offset : offset + micro], cfg, device, training=True)
                    with autocast(device, cfg.training.precision):
                        nll, kl, stats = forward(x)
                        rate = kl.sum(1)
                        loss = (nll + rate).sum() / (local_batch * dimensions)
                    loss.backward()
                    totals += torch.stack([nll.detach().sum(), rate.detach().sum()]) / local_batch
                    del x, nll, kl, rate, loss, stats
            result = update(model, ema, optimizer, cfg.training, step, guard)
            step += 1
            window_count += 1
            window_skips += int(not result["accepted"])
            if world > 1:
                dist.all_reduce(totals)
                totals /= world
            if step % cfg.training.log_every == 0:
                record = {
                    "epoch": epoch + 1,
                    "step": step,
                    "lr": lr,
                    "reconstruction_nats": float(totals[0]),
                    "rate_nats": float(totals[1]),
                    "nelbo_nats": float(totals.sum()),
                    **result,
                }
                # JSON represents nonfinite gradient norms with null.
                record = {
                    k: None if isinstance(v, float) and not math.isfinite(v) else v
                    for k, v in record.items()
                }
                if rank == 0:
                    print(json.dumps(record), flush=True)
                    with (args.output / "metrics.jsonl").open("a") as stream:
                        stream.write(json.dumps(record, allow_nan=False) + "\n")
                last = args.output / "last.pt"
                if (
                    window_skips >= cfg.training.recovery_skip_fraction * window_count
                    and last.exists()
                ):
                    recovery = read_checkpoint(last)
                    model.load_state_dict(recovery["ema"], strict=True)
                    ema.load_state_dict(recovery["ema"], strict=True)
                    optimizer.load_state_dict(recovery["opt"])
                    del recovery
                    if rank == 0:
                        print(
                            "Recovered online/EMA weights and optimizer from the last epoch.",
                            flush=True,
                        )
                window_count = window_skips = 0
            if args.max_updates and step >= args.max_updates:
                if rank == 0:
                    write_json(
                        args.output / "stop.json",
                        {
                            "updates": step,
                            "epoch_in_progress": epoch + 1,
                            "completed_training": False,
                        },
                    )
                finish()
                return
        guard.update(window_count=window_count, window_skips=window_skips)
        save_checkpoint(
            args.output / "last.pt",
            model,
            ema,
            optimizer,
            cfg,
            epoch + 1,
            step,
            guard,
            device,
            rank,
            world,
        )
        if world > 1:
            dist.barrier()
        if args.stop_after_epoch and epoch + 1 >= args.stop_after_epoch:
            break
    finish()


if __name__ == "__main__":
    main()
