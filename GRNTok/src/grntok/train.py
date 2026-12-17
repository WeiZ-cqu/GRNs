"""Train the ImageNet-1K presets with epoch-boundary, full-state resumption."""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from .adversarial import LeCAM
from .config import load_config
from .data import seed_worker, training_dataset
from .discriminator import DinoDiscriminator
from .engine import train_step
from .losses import VGGPerceptualLoss
from .model import GRNTok
from .runtime import (
    append_json,
    initialize_distributed,
    load_training_checkpoint,
    optimizer_to,
    restore_rng,
    save_training_checkpoint,
    seed_everything,
    write_json,
)
from .schedule import gan_phase, tokenizer_learning_rate


def wrap_distributed(model, device, world_size, unused=False):
    if world_size == 1:
        return model
    return DistributedDataParallel(
        model,
        device_ids=[device.index] if device.type == "cuda" else None,
        broadcast_buffers=False,
        find_unused_parameters=unused,
    )


def create_discriminator(config, device, world_size, weights=None, state=None):
    model = DinoDiscriminator(config.gan, weights, load_pretrained=state is None).to(device)
    if state is not None:
        model.load_state_dict(state, strict=True)
    optimizer = torch.optim.AdamW(
        model.heads.parameters(),
        lr=config.optimizer.discriminator_lr,
        betas=config.optimizer.discriminator_betas,
        weight_decay=config.optimizer.weight_decay,
    )
    return wrap_distributed(model, device, world_size), optimizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root", required=True, help="ImageNet root containing train/.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume", help="Full-state checkpoint from this package.")
    parser.add_argument("--dino-weights", help="Optional local official DINO ViT-S/16 weights.")
    args = parser.parse_args()
    config = load_config(args.config)
    device, rank, world = initialize_distributed()
    if config.training.global_batch_size % world:
        raise ValueError("Global batch size must be divisible by the number of processes.")
    if (
        device.type == "cuda"
        and config.training.precision == "bf16"
        and not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("The selected CUDA device does not support BF16.")
    output_dir = Path(args.output)
    if not args.resume and (output_dir / "run.json").exists():
        raise FileExistsError("Output already contains a run; use --resume or a new directory.")
    seed_everything(config.training.seed + rank)
    network = GRNTok(config.model).to(device)
    optimizer = torch.optim.AdamW(
        network.parameters(),
        lr=config.optimizer.tokenizer_lr,
        betas=config.optimizer.tokenizer_betas,
        weight_decay=config.optimizer.weight_decay,
    )
    discriminator = discriminator_optimizer = None
    lecam = LeCAM(config.gan.lecam_ema_decay).to(device)
    first_epoch, step_count, checkpoint = 1, 0, None
    if args.resume:
        checkpoint = load_training_checkpoint(args.resume)
        network.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        optimizer_to(optimizer, device)
        first_epoch = checkpoint["epoch"] + 1
        step_count = checkpoint["global_step"]
        if checkpoint["discriminator"] is not None:
            discriminator, discriminator_optimizer = create_discriminator(
                config, device, world, state=checkpoint["discriminator"]
            )
            discriminator_optimizer.load_state_dict(checkpoint["discriminator_optimizer"])
            optimizer_to(discriminator_optimizer, device)
        if checkpoint["lecam"] is not None:
            lecam.load_state_dict(checkpoint["lecam"])
    model = wrap_distributed(network, device, world, unused=True)
    perceptual = VGGPerceptualLoss().to(device)
    train_data = training_dataset(args.data_root, config)
    sampler = DistributedSampler(
        train_data,
        num_replicas=world,
        rank=rank,
        shuffle=True,
        seed=config.training.seed,
        drop_last=True,
    )
    loader_generator = torch.Generator()
    loader = DataLoader(
        train_data,
        batch_size=config.training.global_batch_size // world,
        sampler=sampler,
        num_workers=config.training.workers,
        pin_memory=True,
        drop_last=True,
        worker_init_fn=seed_worker,
        generator=loader_generator,
        multiprocessing_context="spawn" if config.training.workers else None,
    )
    if rank == 0:
        write_json(
            output_dir / "run.json",
            {
                "config": config.to_dict(),
                "parameter_counts": network.parameter_counts(),
                "world_size": world,
                "torch_version": str(torch.__version__),
                "steps_per_epoch": len(loader),
                "resume_from": str(args.resume) if args.resume else None,
            },
        )
    if checkpoint is not None:
        if rank < len(checkpoint["rng_states"]):
            restore_rng(checkpoint["rng_states"][rank], device)
        del checkpoint
    try:
        for epoch in range(first_epoch, config.training.epochs + 1):
            model.train()
            sampler.set_epoch(epoch)
            loader_generator.manual_seed(config.training.seed + epoch * world + rank)
            d_active, _ = gan_phase(epoch, config)
            if d_active and discriminator is None:
                discriminator, discriminator_optimizer = create_discriminator(
                    config, device, world, weights=args.dino_weights
                )
            if discriminator is not None:
                discriminator.train()
            started = time.monotonic()
            for batch_index, (images, _) in enumerate(loader):
                progress = epoch - 1 + (batch_index + 1) / len(loader)
                learning_rate = tokenizer_learning_rate(progress, config)
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate
                metrics = train_step(
                    model,
                    images.to(device, non_blocking=True),
                    perceptual,
                    optimizer,
                    config,
                    epoch,
                    discriminator,
                    discriminator_optimizer,
                    lecam,
                )
                step_count += 1
                if (batch_index + 1) % config.training.log_every == 0 or batch_index + 1 == len(
                    loader
                ):
                    names = sorted(metrics)
                    values = torch.stack([metrics[name].float() for name in names])
                    if world > 1:
                        dist.all_reduce(values)
                        values /= world
                    if rank == 0:
                        record = dict(zip(names, values.cpu().tolist()))
                        record.update(
                            epoch=epoch,
                            step=step_count,
                            lr=learning_rate,
                            completed_batches=batch_index + 1,
                            elapsed_seconds=time.monotonic() - started,
                        )
                        append_json(output_dir / "train.jsonl", record)
                        print(json.dumps(record), flush=True)
            save_training_checkpoint(
                output_dir / "latest.pt",
                model,
                optimizer,
                discriminator,
                discriminator_optimizer,
                config,
                epoch,
                step_count,
                device,
                rank,
                world,
                lecam,
            )
            if world > 1:
                dist.barrier()
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
