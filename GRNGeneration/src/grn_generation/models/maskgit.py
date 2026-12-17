"""MaskGIT with factorized routing-token predictions."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from .positions import get_2d_sincos_pos_embed


def precompute_freqs_cis_2d(dim: int, h: int, w: int, theta: float = 10000.0):
    dim_h = dim // 2
    dim_w = dim - dim_h
    freqs_h = 1.0 / theta ** (torch.arange(0, dim_h, 2).float() / dim_h)
    freqs_w = 1.0 / theta ** (torch.arange(0, dim_w, 2).float() / dim_w)
    grid_h = torch.arange(h, dtype=torch.float32)
    grid_w = torch.arange(w, dtype=torch.float32)
    freqs_h = torch.outer(grid_h, freqs_h).view(h, 1, -1).expand(h, w, -1)
    freqs_w = torch.outer(grid_w, freqs_w).view(1, w, -1).expand(h, w, -1)
    freqs = torch.cat([freqs_h, freqs_w], dim=-1).reshape(h * w, -1)
    return (torch.cos(freqs), torch.sin(freqs))


@torch.jit.script
def apply_rotary_emb_fused(
    xq: torch.Tensor, xk: torch.Tensor, freqs_cos: torch.Tensor, freqs_sin: torch.Tensor
):
    xq_r, xq_i = xq.float().reshape(xq.shape[:-1] + (-1, 2)).unbind(-1)
    xk_r, xk_i = xk.float().reshape(xk.shape[:-1] + (-1, 2)).unbind(-1)
    freqs_cos = freqs_cos.unsqueeze(0).unsqueeze(1)
    freqs_sin = freqs_sin.unsqueeze(0).unsqueeze(1)
    xq_out_r = xq_r * freqs_cos - xq_i * freqs_sin
    xq_out_i = xq_r * freqs_sin + xq_i * freqs_cos
    xk_out_r = xk_r * freqs_cos - xk_i * freqs_sin
    xk_out_i = xk_r * freqs_sin + xk_i * freqs_cos
    xq_out = torch.stack([xq_out_r, xq_out_i], dim=-1).flatten(3)
    xk_out = torch.stack([xk_out_r, xk_out_i], dim=-1).flatten(3)
    return (xq_out.type_as(xq), xk_out.type_as(xk))


@torch.jit.script
def modulate_fused(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(256, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size)
        )

    def forward(self, t):
        t = t * 1000
        half = 128
        freqs = torch.exp(-math.log(10000.0) * torch.arange(0, half, device=t.device) / half)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(embedding)


class LayerEmbedder(nn.Module):
    def __init__(self, max_l, hidden_size):
        super().__init__()
        self.embedding = nn.Embedding(max_l, hidden_size)
        self.mlp = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, hidden_size))

    def forward(self, layer_id):
        return self.mlp(self.embedding(layer_id))


class UViTBlock(nn.Module):
    def __init__(self, dim, n_heads, mlp_ratio=4.0, is_out_block=False):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.is_out_block = is_out_block
        if self.is_out_block:
            self.skip_proj = nn.Linear(2 * dim, dim)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn_qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)
        self.attn_out = nn.Linear(dim, dim, bias=False)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(mlp_ratio * dim)),
            nn.GELU(approximate="tanh"),
            nn.Linear(int(mlp_ratio * dim), dim),
        )
        self.adaLN_modulation = nn.Linear(dim, 6 * dim)
        nn.init.constant_(self.adaLN_modulation.weight, 0)
        nn.init.constant_(self.adaLN_modulation.bias, 0)

    def forward(self, x, c, freqs_cos, freqs_sin, skip=None):
        if self.is_out_block and skip is not None:
            x = self.skip_proj(torch.cat([x, skip], dim=-1))
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(
            c
        ).chunk(6, dim=-1)
        x_skip = x
        x = modulate_fused(self.norm1(x), shift_msa, scale_msa)
        B, S, C = x.shape
        qkv = self.attn_qkv(x).reshape(B, S, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = (qkv[0], qkv[1], qkv[2])
        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k = apply_rotary_emb_fused(q, k, freqs_cos, freqs_sin)
        q, k, v = (q.contiguous(), k.contiguous(), v.contiguous())
        attn_out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        attn_out = attn_out.transpose(1, 2).reshape(B, S, C)
        x = x_skip + gate_msa.unsqueeze(1) * self.attn_out(attn_out)
        x_skip = x
        x = modulate_fused(self.norm2(x), shift_mlp, scale_mlp)
        x = x_skip + gate_mlp.unsqueeze(1) * self.mlp(x)
        return x


class UViTMaskGITTransformer(nn.Module):
    def __init__(
        self,
        num_experts=8,
        num_classes=1000,
        max_h=16,
        max_w=16,
        max_l=12,
        dim=768,
        n_heads=12,
        depths=24,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.dim = dim
        self.total_vocab_size = num_experts * max_l
        self.mask_id = self.total_vocab_size
        self.token_embed = nn.Embedding(self.total_vocab_size + 1, dim)
        self.null_class = num_classes
        self.label_embed = nn.Embedding(num_classes + 1, dim)
        self.time_embed = TimestepEmbedder(dim)
        self.layer_embed = LayerEmbedder(max_l, dim)
        half_depth = max(0, (depths - 1) // 2)
        self.in_blocks = nn.ModuleList(
            [UViTBlock(dim, n_heads, is_out_block=False) for _ in range(half_depth)]
        )
        self.mid_blocks = nn.ModuleList(
            [UViTBlock(dim, n_heads, is_out_block=False) for _ in range(depths - 2 * half_depth)]
        )
        self.out_blocks = nn.ModuleList(
            [UViTBlock(dim, n_heads, is_out_block=True) for _ in range(half_depth)]
        )
        self.norm_final = nn.LayerNorm(dim, elementwise_affine=False)
        self.head = nn.Linear(dim, self.total_vocab_size)
        head_dim = dim // n_heads
        freqs_cos, freqs_sin = precompute_freqs_cis_2d(head_dim, max_h, max_w)
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)
        self.max_seq_len = max_h * max_w
        self.register_buffer("pos_embed", torch.zeros(1, self.max_seq_len, dim))
        self.initialize_weights()

    def initialize_weights(self):
        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.max_seq_len**0.5))
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

    def forward(self, embeds, t, label):
        dummy_layer_id = torch.zeros(1, dtype=torch.long, device=embeds.device)
        dummy_c = self.layer_embed(dummy_layer_id).sum() * 0.0
        c = self.time_embed(t) + self.label_embed(label) + dummy_c
        B, S, _ = embeds.shape
        embeds = embeds + self.pos_embed
        f_cos = self.freqs_cos[:S]
        f_sin = self.freqs_sin[:S]
        skips = []
        for block in self.in_blocks:
            embeds = block(embeds, c, f_cos, f_sin)
            skips.append(embeds)
        for block in self.mid_blocks:
            embeds = block(embeds, c, f_cos, f_sin)
        for block in self.out_blocks:
            skip_feat = skips.pop()
            embeds = block(embeds, c, f_cos, f_sin, skip=skip_feat)
        embeds = self.norm_final(embeds)
        return self.head(embeds)


class DiscreteMaskGIT(nn.Module):
    def __init__(
        self,
        num_experts=8,
        num_classes=1000,
        max_h=16,
        max_w=16,
        max_l=12,
        dim=768,
        n_heads=12,
        depths=24,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.max_l = max_l
        self.class_dropout = 0.1
        self.mask_time_power = 1.47
        self.model = UViTMaskGITTransformer(
            num_experts=num_experts,
            num_classes=num_classes,
            max_h=max_h,
            max_w=max_w,
            max_l=max_l,
            dim=dim,
            n_heads=n_heads,
            depths=depths,
        )
        self.mask_id = self.model.mask_id
        self.total_vocab_size = self.model.total_vocab_size

    @property
    def device(self):
        return next(self.parameters()).device

    def _arccos_schedule(self, t):
        return torch.acos(t) / (math.pi * 0.5)

    def forward(self, batch):
        indices, labels, N_tensor, L_tensor = batch
        B, S, L_val = indices.shape
        labels = labels.clamp(0, self.model.null_class)
        cfg_drop_mask = torch.rand((B,), device=self.device) < self.class_dropout
        labels_dropped = torch.where(
            cfg_drop_mask, torch.tensor(self.model.null_class, device=self.device), labels
        )
        t_uniform = torch.rand((B,), device=self.device)
        shift_gamma = self.mask_time_power
        t = t_uniform**shift_gamma
        mask_ratio = self._arccos_schedule(t)
        total_sub_tokens = S * L_val
        num_global_masked = (total_sub_tokens * mask_ratio).round().clamp(min=1).long()
        batch_randperm = torch.rand((B, total_sub_tokens), device=self.device).argsort(dim=1)
        spatial_mask = batch_randperm < num_global_masked.view(-1, 1)
        spatial_mask = spatial_mask.view(B, S, L_val)
        shift_offset = torch.arange(L_val, device=self.device) * self.num_experts
        shifted_indices = indices + shift_offset.view(1, 1, L_val)
        masked_tokens = torch.where(spatial_mask, self.mask_id, shifted_indices)
        final_embeds = self.model.token_embed(masked_tokens).sum(dim=2)
        logits = self.model(final_embeds, t, labels_dropped)
        logits = logits.view(B, S, L_val, self.num_experts)
        loss = F.cross_entropy(
            logits.reshape(-1, self.num_experts), indices.reshape(-1), reduction="none"
        ).view(B, S, L_val)
        loss_per_sample = (loss * spatial_mask.float()).sum(dim=(1, 2)) / (
            spatial_mask.sum(dim=(1, 2)) + 1e-08
        )
        return loss_per_sample.mean()
