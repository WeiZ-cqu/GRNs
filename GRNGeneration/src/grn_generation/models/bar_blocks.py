"""Adapted from BAR; see LICENSES/BAR-Apache-2.0.txt and THIRD_PARTY_NOTICES.md."""

import torch
import torch.nn.functional as F
from timm.layers import Mlp
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-06, elementwise_affine: bool = True):
        super().__init__()
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        if self.elementwise_affine:
            self.weight = nn.Parameter(torch.ones(dim))
        else:
            self.register_parameter("weight", None)

    @torch.amp.autocast(device_type="cuda", enabled=False)
    def forward(self, x):
        input_dtype = x.dtype
        x = x.float()
        output = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        if self.elementwise_affine:
            output = output * self.weight
        return output.to(input_dtype)


class SwiGLUFFN(nn.Module):
    def __init__(
        self, in_features, hidden_features=None, out_features=None, drop=0.0, bias=True
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.w12 = nn.Linear(in_features, 2 * hidden_features, bias=bias)
        self.w3 = nn.Linear(hidden_features, out_features, bias=bias)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x12 = self.w12(x)
        x1, x2 = x12.chunk(2, dim=-1)
        hidden = F.silu(x1) * x2
        hidden = self.drop(hidden)
        return self.w3(hidden)


def init_weights(module):
    if (
        isinstance(module, nn.Linear)
        or isinstance(module, nn.Conv1d)
        or isinstance(module, nn.Conv2d)
        or isinstance(module, nn.Conv3d)
    ):
        module.weight.data = nn.init.trunc_normal_(module.weight.data, mean=0.0, std=0.02)
        if module.bias is not None:
            module.bias.data.zero_()
    elif isinstance(module, nn.Embedding):
        module.weight.data = nn.init.trunc_normal_(module.weight.data, mean=0.0, std=0.02)
    elif isinstance(module, (nn.LayerNorm, RMSNorm)):
        if hasattr(module, "bias") and module.bias is not None:
            module.bias.data.zero_()
        if module.weight is not None:
            module.weight.data.fill_(1.0)


class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        qk_norm: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        norm_layer=nn.LayerNorm,
        rope: nn.Module = None,
        target_aware_rope: bool = False,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, "dim should be divisible by num_heads"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** (-0.5)
        self.fused_attn = True
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.kv_cache = False
        self.k_cache = None
        self.v_cache = None
        self.rope = rope
        self.target_aware_rope = target_aware_rope
        if target_aware_rope:
            assert num_heads % 2 == 0, "num_heads must be even for target_aware_rope"

    def reset_kv_cache(self):
        self.k_cache = None
        self.v_cache = None

    def forward(
        self, x: torch.Tensor, attn_mask=None, rope_order=None, target_rope_order=None
    ) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = (self.q_norm(q), self.k_norm(k))
        if self.rope is not None:
            if self.target_aware_rope and target_rope_order is not None:
                half_heads = self.num_heads // 2
                q_current = q[:, :half_heads]
                q_target = q[:, half_heads:]
                q_current = self.rope(q_current, rope_order=rope_order)
                q_target = self.rope(q_target, rope_order=target_rope_order)
                q = torch.cat([q_current, q_target], dim=1)
                k = self.rope(k, rope_order=rope_order)
            else:
                q = self.rope(q, rope_order=rope_order)
                k = self.rope(k, rope_order=rope_order)
        if self.kv_cache:
            if self.k_cache is None and self.v_cache is None:
                k_cache = k
                v_cache = v
            else:
                assert N in [1, 2], f"x.shape {x.shape}"
                k_cache = torch.cat([self.k_cache, k], dim=-2)
                v_cache = torch.cat([self.v_cache, v], dim=-2)
            self.k_cache = k_cache
            self.v_cache = v_cache
            k = k_cache
            v = v_cache
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


class FinalLayer(nn.Module):
    def __init__(self, dim, norm_layer=RMSNorm):
        super().__init__()
        self.norm_final = norm_layer(dim)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))

    def forward(self, x, c):
        scale, shift = self.adaLN_modulation(c).chunk(2, dim=-1)
        x = modulate(self.norm_final(x), shift, scale)
        return x


class Block(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        qk_norm: bool = False,
        proj_drop: float = 0.0,
        attn_drop: float = 0.0,
        act_layer: nn.Module = nn.GELU,
        use_swiglu: bool = False,
        use_adaln: bool = False,
        norm_layer=RMSNorm,
        rope: nn.Module = None,
        target_aware_rope: bool = False,
    ) -> None:
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            norm_layer=norm_layer,
            rope=rope,
            target_aware_rope=target_aware_rope,
        )
        self.norm2 = norm_layer(dim)
        if use_swiglu:
            self.mlp = SwiGLUFFN(
                in_features=dim, hidden_features=int(2 / 3 * int(dim * mlp_ratio)), drop=proj_drop
            )
        else:
            self.mlp = Mlp(
                in_features=dim,
                hidden_features=int(dim * mlp_ratio),
                act_layer=act_layer,
                drop=proj_drop,
            )
        self.use_adaln = use_adaln
        if self.use_adaln:
            self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True))

    def forward(
        self, x: torch.Tensor, attn_mask=None, c=None, rope_order=None, target_rope_order=None
    ) -> torch.Tensor:
        if self.use_adaln:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(
                c
            ).chunk(6, dim=-1)
            x = x + gate_msa * self.attn(
                modulate(self.norm1(x), shift_msa, scale_msa),
                attn_mask=attn_mask,
                rope_order=rope_order,
                target_rope_order=target_rope_order,
            )
            x = x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        else:
            x = x + self.attn(
                self.norm1(x),
                attn_mask=attn_mask,
                rope_order=rope_order,
                target_rope_order=target_rope_order,
            )
            x = x + self.mlp(self.norm2(x))
        return x
