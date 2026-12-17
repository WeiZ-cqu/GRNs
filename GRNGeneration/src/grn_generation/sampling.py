"""Stagewise and single-stage MaskGIT sampling and spatial-autoregressive BAR."""

import math

import torch
import torch.nn.functional as F

from .config import ExperimentConfig

HALF_PI = math.pi * 0.5


def _arccos_remaining(progress):
    return math.acos(min(1.0, progress)) / HALF_PI


def _gumbel_like(tensor):
    noise = torch.zeros_like(tensor).uniform_(0, 1)
    return -torch.log((-torch.log(noise.clamp(min=1e-20))).clamp(min=1e-20))


def _baseline_guidance(options, progress):
    """Evaluate the cosine guidance ramp at the start of a sampling step."""
    weight = 0.5 * (1.0 - math.cos(math.pi * progress))
    scale = 1.0 + (options.baseline_cfg_max - 1.0) * weight
    return 1.0 if abs(scale - 1.0) < options.baseline_cfg_epsilon else scale


@torch.no_grad()
def sample_maskgit(model, labels, config: ExperimentConfig, trace: list | None = None):
    """Return integer trajectories [batch, spatial positions, routing layers].

    Adaptive guidance calibrates an image-specific scale once at the start of
    stage two. Fixed guidance uses the specified scale throughout each stage.
    The baseline uses a single confidence-ordered stage with a cosine CFG ramp.
    """
    model.eval()
    net, options = model.model, config.sampling
    device = labels.device
    batch, experts = len(labels), model.num_experts
    positions, layers = config.model.grid_size**2, config.model.routing_layers
    total = positions * layers
    null = torch.full_like(labels, net.null_class)
    offsets = (torch.arange(layers, device=device) * experts).view(1, 1, layers)
    one = torch.tensor(1, device=device)
    inf = torch.tensor(float("inf"), device=device)
    baseline = options.cfg_mode == "baseline"
    stage_steps = [options.baseline_steps] if baseline else options.stage_steps
    boundaries = [1.0, 0.0] if baseline else [1.0, *options.mask_boundaries, 0.0]
    if not stage_steps or min(stage_steps) < 1:
        raise ValueError("Each sampling stage needs at least one step.")
    if len(boundaries) != len(stage_steps) + 1:
        raise ValueError("Each adjacent pair of stages needs one mask boundary.")
    tokens = torch.zeros((batch, positions, layers), dtype=torch.long, device=device)
    masked = torch.ones_like(tokens, dtype=torch.bool)

    def commit(confidence, keep, counts, sampled, final=False):
        nonlocal tokens, masked
        confidence = torch.where(masked, confidence, inf)
        length = torch.full((batch, 1), keep, device=device)
        length = torch.maximum(
            one, torch.minimum(torch.maximum(counts.view(batch, 1) - 1, one), length)
        )
        flat = confidence.view(batch, total)
        sorted_confidence, _ = torch.sort(flat, dim=1)
        cutoff = torch.gather(sorted_confidence, 1, length.long() - 1)
        tokens = torch.where(masked, sampled, tokens)
        if final:
            masked.zero_()
        else:
            # Include all components tied at the confidence cutoff.
            masked = (flat <= cutoff).view(batch, positions, layers)

    def state():
        counts = masked.view(batch, -1).sum(dim=1)
        time = torch.cos(counts.float() / total * HALF_PI)
        embeddings = net.token_embed(torch.where(masked, model.mask_id, tokens + offsets)).sum(2)
        return counts, time, embeddings

    def guided(embeddings, time):
        logits = net(
            torch.cat([embeddings, embeddings]),
            torch.cat([time, time]),
            torch.cat([labels, null]),
        )
        return logits.float().view(2 * batch, positions, layers, experts).chunk(2)

    def record(stage, iteration, scale):
        if trace is not None:
            values = scale.detach().cpu().tolist() if torch.is_tensor(scale) else [float(scale)]
            trace.append(
                {
                    "stage": stage,
                    "iteration": iteration,
                    "cfg": values,
                    "masked_components": masked.flatten(1).sum(1).cpu().tolist(),
                }
            )

    def stage_value(values, index):
        return values[min(index, len(values) - 1)]

    for stage, steps in enumerate(stage_steps):
        start = float(masked.flatten(1).sum(1).float().mean()) / total
        lower_ratio, target = boundaries[stage : stage + 2]
        progress_start = 0.0 if stage == 0 else math.cos(lower_ratio * HALF_PI)
        progress_end = math.cos(target * HALF_PI)
        high, low = _arccos_remaining(progress_start), _arccos_remaining(progress_end)
        schedule = (
            options.baseline_mask if baseline else stage_value(options.stage_schedules, stage)
        )
        selection = "confidence" if baseline else stage_value(options.stage_selection, stage)
        scales = None
        adaptive = options.cfg_mode == "original_adaptive" and stage == 1
        for step in range(steps):
            fraction = (step + 1) / steps
            counts, time, embeddings = state()
            scale = (
                _baseline_guidance(options, step / steps)
                if baseline
                else stage_value(options.stage_cfg, stage)
            )
            if scale == 1 and not adaptive:
                logits = (
                    net(embeddings, time, labels).float().view(batch, positions, layers, experts)
                )
            else:
                conditional, unconditional = guided(embeddings, time)
                difference = conditional - unconditional
                if adaptive:
                    if scales is None:
                        log_conditional = torch.log_softmax(conditional, dim=-1)
                        mask_float = masked.float()
                        normalizer = mask_float.sum((1, 2)).clamp(min=1.0)

                        def divergence(values):
                            logs = torch.log_softmax(
                                unconditional + values.view(batch, 1, 1, 1) * difference, dim=-1
                            )
                            return (
                                (logs.exp() * (logs - log_conditional)).sum(-1) * mask_float
                            ).sum((1, 2)) / normalizer

                        lower = torch.full((batch,), float(options.adaptive_cfg_min), device=device)
                        upper = torch.full((batch,), float(options.adaptive_cfg_max), device=device)
                        exceeds = divergence(upper) > options.adaptive_kl_budget
                        for _ in range(options.adaptive_bisection_steps):
                            middle = 0.5 * (lower + upper)
                            excessive = divergence(middle) > options.adaptive_kl_budget
                            upper = torch.where(excessive, middle, upper)
                            lower = torch.where(excessive, lower, middle)
                        scales = torch.where(
                            exceeds,
                            0.5 * (lower + upper),
                            torch.full((batch,), float(options.adaptive_cfg_max), device=device),
                        ).clamp(min=options.adaptive_cfg_min)
                    scale = scales
                    logits = unconditional + scales.view(batch, 1, 1, 1) * difference
                else:
                    logits = unconditional + scale * difference
            probabilities = F.softmax(logits / options.temperature, dim=-1)
            sampled = torch.distributions.Categorical(probs=probabilities).sample()
            if schedule == "arccos":
                progress = progress_start + (progress_end - progress_start) * fraction
                ratio = (_arccos_remaining(progress) - low) / (high - low)
            elif schedule == "cosine":
                ratio = math.cos(fraction * HALF_PI)
            elif schedule == "linear":
                ratio = 1 - fraction
            else:
                raise ValueError(f"Unknown mask schedule: {schedule}")
            keep = math.floor(total * (target + (start - target) * ratio))
            if selection == "confidence":
                sampled_probabilities = probabilities.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
                if baseline:
                    # Anneal selection noise by the progress at the end of the step.
                    noise_scale = options.baseline_gumbel * (1.0 - fraction)
                else:
                    noise_scale = options.selection_gumbel * (
                        1 - min(1.0, max(0.0, math.cos(keep / total * HALF_PI)))
                    )
                confidence = sampled_probabilities.clamp(min=1e-20).log()
                confidence = confidence + noise_scale * _gumbel_like(sampled_probabilities)
            else:
                confidence = torch.rand_like(probabilities[..., 0])
            commit(
                confidence,
                keep,
                counts,
                sampled,
                final=stage == len(stage_steps) - 1 and step == steps - 1,
            )
            record(stage + 1, step + 1, scale)
    return tokens


@torch.no_grad()
def sample_bar_head(head, conditions, scale, use_cfg, temperature=1.0, iterations=None):
    """Commit routing components in random order along a linear mask schedule."""
    batch = conditions.shape[0] // 2 if use_cfg else conditions.shape[0]
    tokens = torch.full((batch, head.seq_len), head.mask_token_id, device=conditions.device)
    iterations = head.seq_len if iterations is None else iterations
    for step in range(iterations):
        remaining = torch.full(
            (conditions.shape[0],),
            1 - step / iterations,
            device=conditions.device,
            dtype=conditions.dtype,
        )
        if use_cfg:
            conditional, unconditional = (
                head.forward_fn(torch.cat([tokens, tokens]), conditions, remaining).float().chunk(2)
            )
            logits = unconditional + scale * (conditional - unconditional)
        else:
            logits = head.forward_fn(tokens, conditions, remaining).float()
        drawn = (logits + temperature * _gumbel_like(logits)).argmax(-1)
        masked = tokens == head.mask_token_id
        if step == iterations - 1:
            tokens = torch.where(masked, drawn, tokens)
        else:
            scores = torch.rand(batch, head.seq_len, device=conditions.device)
            scores = scores.masked_fill(~masked, float("-inf"))
            target = math.ceil(head.seq_len * (step + 1) / iterations)
            count = target - math.ceil(head.seq_len * step / iterations)
            commit = torch.zeros_like(masked).scatter_(1, scores.topk(count, dim=-1).indices, True)
            tokens = torch.where(commit, drawn, tokens)
    return tokens


@torch.no_grad()
def sample_bar(model, labels, config: ExperimentConfig, trace: list | None = None):
    """Raster-order BAR sampling with separate spatial and masked-head steps."""
    model.eval()
    options = config.sampling
    condition = model.preprocess_condition(labels, cond_drop_prob=0.0)
    tokens = torch.full((len(labels), 0), -1, device=labels.device)
    orders = model.get_raster_orders(tokens)
    use_cfg = options.bar_cfg_start != 1 or options.bar_cfg_end != 1
    cfg_orders = torch.cat([orders, orders]) if use_cfg else orders
    model.disable_kv_cache()
    if options.bar_kv_cache:
        model.enable_kv_cache()
    try:
        for position in range(model.image_seq_len):
            # Spatial progress runs from zero to (sequence_length - 1) / sequence_length.
            scale = options.bar_cfg_start + (options.bar_cfg_end - options.bar_cfg_start) * (
                position / model.image_seq_len
            )
            if use_cfg:
                context = model.forward_fn(
                    torch.cat([tokens, tokens]),
                    torch.cat([condition, model.get_none_condition(condition)]),
                    orders=cfg_orders,
                    is_sampling=True,
                )[:, -1].reshape(-1, 1, model.lm_head.width)
            else:
                context = model.forward_fn(tokens, condition, orders=orders, is_sampling=True)
                context = context[:, -1].reshape(-1, 1, model.lm_head.width)
            drawn = sample_bar_head(
                model.lm_head,
                context,
                scale,
                use_cfg,
                options.temperature,
                options.bar_head_iterations,
            )
            tokens = torch.cat([tokens, drawn], dim=-1)
            if trace is not None:
                trace.append(
                    {
                        "position": position,
                        "cfg": scale,
                        "head_iterations": options.bar_head_iterations,
                    }
                )
    finally:
        model.disable_kv_cache()
    return tokens.view(len(labels), model.image_seq_len, model.vq_split_channel)


def sample_codes(model, labels, config, trace=None):
    if labels.ndim != 1 or torch.any((labels < 0) | (labels >= config.model.num_classes)):
        raise ValueError("Labels must be a vector of valid class indices.")
    sampler = sample_maskgit if config.model.kind == "maskgit" else sample_bar
    return sampler(model, labels, config, trace)
