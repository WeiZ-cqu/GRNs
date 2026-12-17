"""NELBO, importance-weighted bounds, and variational coding rate."""

import argparse
import math
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset

from .config import load_config
from .data import ImageArray, model_input
from .model import n_dims
from .runtime import autocast, finish, initialize, load_model, seed_all, write_json


@torch.no_grad()
def estimate_batch(model, x, samples, chunk, precision="bf16"):
    """Use exactly S trajectories, with one fixed observed image per estimate.

    NELBO uses exact conditional KLs; IW uses sampled log p(tau)-log q(tau|x).
    Consequently S=1 agrees in expectation, not necessarily sample by sample.
    """
    if samples < 1 or chunk < 1 or len(x) > chunk:
        raise ValueError(
            "Positive sampling budgets and an image batch no larger than chunk are required"
        )
    batch = len(x)
    log_total = torch.full((batch,), -float("inf"), device=x.device, dtype=torch.float64)
    reconstruction = torch.zeros(batch, device=x.device, dtype=torch.float64)
    rates = torch.zeros(batch, len(model.dec.layers), device=x.device, dtype=torch.float64)
    done = 0
    while done < samples:
        count = min(samples - done, max(1, chunk // batch))
        repeated = x.repeat_interleave(count, 0)
        with autocast(x.device, precision):
            output, statistics = model.dec(model.enc(repeated), len(repeated), "eval")
            logpx = model.logp(repeated, output)
            kl = torch.stack([s["kl"].sum((1, 2)) for s in statistics], 1)
            log_weight = logpx + sum((s["lp"] - s["lq"]).sum((1, 2)) for s in statistics)
        log_total = torch.logaddexp(
            log_total, torch.logsumexp(log_weight.double().view(batch, count), 1)
        )
        reconstruction += -logpx.double().view(batch, count).sum(1)
        rates += kl.double().view(batch, count, -1).sum(1)
        done += count
    reconstruction /= samples
    rates /= samples
    return {
        "iw_nats": -log_total + math.log(samples),
        "nelbo_nats": reconstruction + rates.sum(1),
        "reconstruction_nats": reconstruction,
        "rate_by_layer_nats": rates,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--weights", choices=["ema", "model"], default="ema")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    p.add_argument("--samples", type=int)
    p.add_argument(
        "--chunk", type=int, help="Maximum forward-pass batch, including repeated trajectories"
    )
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    cfg = load_config(args.config)
    device, rank, world = initialize(args.device)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    seed_all(args.seed + rank)
    model, _, checkpoint = load_model(args.checkpoint, args.weights, device, cfg.model)
    data = ImageArray(args.data / "test.npy", cfg, "evaluation")
    count = min(len(data), args.limit) if args.limit else len(data)
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    default_samples, default_chunk = (1000, 500) if cfg.data.dataset == "mnist" else (32, 1)
    samples = args.samples if args.samples is not None else default_samples
    chunk = args.chunk if args.chunk is not None else default_chunk
    if min(samples, chunk) < 1:
        p.error("Sample count and forward batch size must be positive.")
    batch_size = max(1, chunk // min(samples, chunk))
    loader = DataLoader(Subset(data, range(rank, count, world)), batch_size=batch_size)
    totals = torch.zeros(4 + len(model.dec.layers), device=device, dtype=torch.float64)
    for index, u8 in enumerate(loader):
        x = model_input(u8, cfg, device)
        result = estimate_batch(model, x, samples, chunk, args.precision)
        totals[0] += len(x)
        totals[1] += result["iw_nats"].sum()
        totals[2] += result["nelbo_nats"].sum()
        totals[3] += result["reconstruction_nats"].sum()
        totals[4:] += result["rate_by_layer_nats"].sum(0)
        if rank == 0 and index % 20 == 0:
            print(f"Evaluated {int(totals[0])} images on rank 0", flush=True)
    if world > 1:
        dist.all_reduce(totals)
    if rank == 0:
        means = totals[1:] / totals[0]
        divisor = 1.0 if cfg.model.lik == "bern" else n_dims(cfg.model.namespace()) * math.log(2)
        record = {
            "dataset": cfg.data.dataset,
            "images": int(totals[0]),
            "samples": samples,
            "forward_batch_size": chunk,
            "unit": "nats" if divisor == 1 else "bpd",
            "iw": float(means[0] / divisor),
            "nelbo": float(means[1] / divisor),
            "reconstruction": float(means[2] / divisor),
            "rate_bits_per_image": float(means[3:].sum() / math.log(2)),
            "rate_bits_by_layer": (means[3:] / math.log(2)).tolist(),
            "layer_resolutions": [layer.res for layer in model.dec.layers],
            "precision": args.precision,
            "checkpoint": checkpoint,
            "partial_evaluation": count != len(data),
        }
        write_json(args.output, record)
        print(record)
    finish()


if __name__ == "__main__":
    main()
