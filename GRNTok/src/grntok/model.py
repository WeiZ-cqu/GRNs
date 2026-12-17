"""Hard expert routing with all-expert straight-through gradients."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import ModelConfig


def positional_encoding(grid: int, width: int) -> Tensor:
    """Fixed two-dimensional sine/cosine decoder initialization."""
    y, x = torch.meshgrid(torch.arange(grid), torch.arange(grid), indexing="ij")
    frequency = 10000.0 ** (-torch.arange(width // 4, dtype=torch.float64) / (width // 4))
    terms = []
    for axis in (x, y):
        phase = axis.flatten().double()[:, None] * frequency[None]
        terms.extend((phase.sin(), phase.cos()))
    return torch.cat(terms, dim=-1).float().unsqueeze(0)


def rotary_encoding(grid: int, head_width: int) -> tuple[Tensor, Tensor]:
    y, x = torch.meshgrid(torch.arange(grid), torch.arange(grid), indexing="ij")
    frequency = 1.0 / (10000 ** (torch.arange(head_width // 4).float() / (head_width // 4)))
    phase = torch.cat([a.flatten().float()[:, None] * frequency for a in (y, x)], dim=-1)
    phase = phase.repeat_interleave(2, dim=-1)
    return phase.sin()[None, None], phase.cos()[None, None]


def apply_rotary(x: Tensor, sin: Tensor, cos: Tensor) -> Tensor:
    paired = x.reshape(*x.shape[:-1], -1, 2)
    real, imag = paired.unbind(-1)
    sine, cosine = sin[..., ::2], cos[..., ::2]
    # Keep the multiply-add rounding of the fused FP32 rotation. Rounding both
    # products separately can change near-tied categorical decisions.
    if x.is_cuda and x.dtype == torch.float32:
        real = real.double()
    rotated = torch.stack((real * cosine - imag * sine, real * sine + imag * cosine), -1)
    return rotated.flatten(-2).to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(width))

    def forward(self, x: Tensor) -> Tensor:
        value = x.float()
        value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6)
        return value.to(x.dtype) * self.scale.to(x.dtype)


class Attention(nn.Module):
    def __init__(self, width: int, heads: int, qk_normalization: bool = False):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.query_norm = RMSNorm(width // heads) if qk_normalization else nn.Identity()
        self.key_norm = RMSNorm(width // heads) if qk_normalization else nn.Identity()

    def forward(self, x: Tensor, rotary: tuple[Tensor, Tensor]) -> Tensor:
        batch, tokens, width = x.shape
        qkv = self.qkv(x).reshape(batch, tokens, 3, self.heads, width // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q = apply_rotary(self.query_norm(q).to(v.dtype), *rotary).to(v.dtype)
        k = apply_rotary(self.key_norm(k).to(v.dtype), *rotary).to(v.dtype)
        value = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        return self.proj(value.transpose(1, 2).reshape(batch, tokens, width))


class FeedForward(nn.Module):
    def __init__(self, width: int, hidden_width: int, bias: bool = True):
        super().__init__()
        self.fc1 = nn.Linear(width, hidden_width, bias=bias)
        self.fc2 = nn.Linear(hidden_width, width, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class RoutedFeedForward(nn.Module):
    """All alternatives supply gate gradients; only hard selections supply FFN gradients.

    The proxy has exactly zero forward value. Its expert outputs are detached,
    so expert/input gradients come exclusively from the selected branch. With
    deterministic experts this matches the full hard-ST weighted sum, including
    its gate gradient. Inference dispatches each token to one expert only.
    """

    def __init__(self, width: int, hidden_width: int, experts: int):
        super().__init__()
        self.experts = nn.ModuleList([FeedForward(width, hidden_width) for _ in range(experts)])

    def forward(self, x: Tensor, indices: Tensor, gates: Tensor | None = None) -> Tensor:
        flat = x.reshape(-1, x.shape[-1])
        choices = indices.reshape(-1)
        selected = torch.zeros_like(flat)
        for k, expert in enumerate(self.experts):
            positions = torch.where(choices == k)[0]
            if positions.numel():
                value = expert(flat.index_select(0, positions)).to(selected.dtype)
                selected = selected.index_copy(0, positions, value)
        if self.training and torch.is_grad_enabled():
            if gates is None:
                raise ValueError("Training requires the full hard straight-through gate vector.")
            weights = gates.reshape(-1, len(self.experts))
            correction = torch.zeros_like(flat)
            for k, expert in enumerate(self.experts):
                with torch.no_grad():
                    candidate = expert(flat).to(flat.dtype)
                coefficient = weights[:, k : k + 1] - weights[:, k : k + 1].detach()
                correction = correction + coefficient.to(flat.dtype) * candidate
            selected = selected + correction
        return selected.reshape_as(x)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig, routed: bool = False):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.width)
        self.norm2 = nn.LayerNorm(cfg.width)
        self.attn = Attention(cfg.width, cfg.attention_heads, qk_normalization=routed)
        self.ffn = (
            RoutedFeedForward(cfg.width, cfg.ffn_width, cfg.experts)
            if routed
            else FeedForward(cfg.width, cfg.ffn_width)
        )

    def forward(
        self,
        x: Tensor,
        rotary: tuple[Tensor, Tensor],
        indices: Tensor | None = None,
        gates: Tensor | None = None,
    ) -> Tensor:
        x = x + self.attn(self.norm1(x), rotary)
        value = self.norm2(x)
        update = (
            self.ffn(value, indices, gates)
            if isinstance(self.ffn, RoutedFeedForward)
            else self.ffn(value)
        )
        return x + update


class ProjectorBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm = RMSNorm(cfg.width)
        self.mlp = FeedForward(cfg.width, cfg.ffn_width, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.mlp(self.norm(x))


class RoutingEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, cfg.width, cfg.patch_size, stride=cfg.patch_size)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.encoder_depth)])
        self.projector = nn.Sequential(*[ProjectorBlock(cfg) for _ in range(cfg.projector_depth)])
        self.routing_heads = nn.ModuleList(
            [nn.Linear(cfg.width, cfg.experts) for _ in range(cfg.routed_layers)]
        )
        sin, cos = rotary_encoding(cfg.grid_size, cfg.width // cfg.attention_heads)
        self.register_buffer("rotary_sin", sin, persistent=False)
        self.register_buffer("rotary_cos", cos, persistent=False)

    def forward(self, images: Tensor) -> Tensor:
        x = self.patch_embed(images).flatten(2).transpose(1, 2)
        for block in self.blocks:
            x = block(x, (self.rotary_sin, self.rotary_cos))
        x = self.projector(x)
        return torch.stack([head(x) for head in self.routing_heads], dim=2)


class ImageHead(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.grid = cfg.grid_size
        self.patch = cfg.patch_size
        self.channels = cfg.patch_output_channels
        width = cfg.refinement_channels
        self.proj = nn.Linear(cfg.width, self.patch**2 * self.channels)
        self.conv_in = nn.Conv2d(self.channels, width, 3, padding=1)
        self.residual = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(width, width, 3, padding=1),
            nn.LeakyReLU(0.2),
        )
        self.output = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(width, 3, 3, padding=1),
        )

    def forward(self, x: Tensor) -> Tensor:
        batch = x.shape[0]
        x = self.proj(x).reshape(batch, self.grid, self.grid, self.channels, self.patch, self.patch)
        x = x.permute(0, 3, 1, 4, 2, 5).reshape(
            batch, self.channels, self.grid * self.patch, self.grid * self.patch
        )
        x = self.conv_in(x)
        return self.output(x + self.residual(x))


class RoutingDecoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.routed_layers = cfg.routed_layers
        self.register_buffer("initial_state", positional_encoding(cfg.grid_size, cfg.width))
        sin, cos = rotary_encoding(cfg.grid_size, cfg.width // cfg.attention_heads)
        self.register_buffer("rotary_sin", sin, persistent=False)
        self.register_buffer("rotary_cos", cos, persistent=False)
        self.blocks = nn.ModuleList(
            [TransformerBlock(cfg, routed=i < cfg.routed_layers) for i in range(cfg.decoder_depth)]
        )
        self.norm = nn.LayerNorm(cfg.width)
        self.image_head = ImageHead(cfg)

    def forward(self, routes: Tensor, gates: Tensor | None = None) -> Tensor:
        x = self.initial_state.expand(routes.shape[0], -1, -1)
        for layer, block in enumerate(self.blocks):
            indices = routes[:, :, layer] if layer < self.routed_layers else None
            weight = (
                gates[:, :, layer] if gates is not None and layer < self.routed_layers else None
            )
            x = block(x, (self.rotary_sin, self.rotary_cos), indices, weight)
        return self.image_head(self.norm(x))


@dataclass
class TokenizerOutput:
    reconstruction: Tensor
    routes: Tensor
    logits: Tensor
    probabilities: Tensor


class GRNTok(nn.Module):
    """The trajectory is the decoder's only image-dependent input."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.encoder = RoutingEncoder(config)
        self.decoder = RoutingDecoder(config)

    def forward(self, images: Tensor) -> TokenizerOutput:
        expected = (3, self.config.image_size, self.config.image_size)
        if tuple(images.shape[1:]) != expected:
            raise ValueError(
                f"Expected BCHW images with shape (*, {expected}), got {tuple(images.shape)}."
            )
        logits = self.encoder(images).float()
        probabilities = logits.softmax(-1)
        if self.training:
            gates = F.gumbel_softmax(logits, tau=self.config.temperature, hard=True, dim=-1)
            routes = gates.argmax(-1)
        else:
            gates = None
            routes = logits.argmax(-1)
        reconstruction = self.decoder(routes, gates)
        return TokenizerOutput(reconstruction, routes, logits, probabilities)

    @torch.no_grad()
    def encode(self, images: Tensor) -> Tensor:
        """Return deterministic integer routes with shape (B, N, L)."""
        return self.encoder(images).argmax(-1)

    @torch.no_grad()
    def decode(self, routes: Tensor) -> Tensor:
        """Decode supplied trajectories, without recomputing or replacing routes."""
        shape = (self.config.grid_size**2, self.config.routed_layers)
        if tuple(routes.shape[1:]) != shape or routes.dtype != torch.long:
            raise ValueError(f"Expected int64 routes of shape (B, {shape[0]}, {shape[1]}).")
        if routes.min() < 0 or routes.max() >= self.config.experts:
            raise ValueError("A route index lies outside its expert bank.")
        return self.decoder(routes)

    def parameter_counts(self) -> dict[str, int]:
        """Count total parameters and the union on one spatial routing path."""
        total = sum(p.numel() for p in self.parameters())
        inactive = 0
        for module in self.modules():
            if isinstance(module, RoutedFeedForward):
                inactive += sum(p.numel() for p in module.experts[0].parameters()) * (
                    len(module.experts) - 1
                )
        return {"total": total, "active_per_spatial_path": total - inactive}
