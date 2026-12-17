"""Adapted from BAR; see LICENSES/BAR-Apache-2.0.txt and THIRD_PARTY_NOTICES.md."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from .bar_blocks import FinalLayer, RMSNorm, SwiGLUFFN, modulate


class ResBlock(nn.Module):
    def __init__(self, channels, norm_layer=RMSNorm):
        super().__init__()
        self.channels = channels
        self.in_ln = norm_layer(channels)
        self.mlp = SwiGLUFFN(in_features=channels, hidden_features=int(2 / 3 * int(channels * 4.0)))
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(channels, 3 * channels, bias=True)
        )

    def forward(self, x, attn_mask=None, c=None):
        shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(3, dim=-1)
        h = modulate(self.in_ln(x), shift_mlp, scale_mlp)
        h = self.mlp(h)
        return x + gate_mlp * h


class GaussianFourierEmbedding(nn.Module):
    def __init__(self, hidden_size: int, embedding_size: int = 256, scale: float = 1.0):
        super().__init__()
        self.embedding_size = embedding_size
        self.scale = scale
        self.W = nn.Parameter(torch.normal(0, self.scale, (embedding_size,)), requires_grad=False)
        self.mlp = nn.Sequential(
            nn.Linear(embedding_size * 2, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )

    def forward(self, t):
        with torch.no_grad():
            W = self.W
        t = t[:, None] * W[None, :] * 2 * torch.pi
        t_embed = torch.cat([torch.sin(t), torch.cos(t)], dim=-1)
        t_embed = self.mlp(t_embed)
        return t_embed


class MaskBitModelingHead(nn.Module):
    def __init__(self, target_codebook_size=2, num_layers=3, width=2048, seq_len=16):
        super(MaskBitModelingHead, self).__init__()
        self.num_layers = num_layers
        self.unmasked_loss_weight = 0.1
        self.mask_logit_std = 0.8
        self.mask_logit_mean = 0.0
        self.width = width
        self.seq_len = seq_len
        norm_layer = RMSNorm
        self.input_embed = nn.Embedding(
            target_codebook_size + 1, math.ceil(self.width / self.seq_len)
        )
        self.input_proj = nn.Linear(
            math.ceil(self.width / self.seq_len) * self.seq_len, self.width, bias=True
        )
        self.ln_pre = norm_layer(self.width)
        self.transformer = nn.ModuleList()
        for i in range(self.num_layers):
            self.transformer.append(ResBlock(channels=self.width, norm_layer=norm_layer))
        self.output_embed = nn.Linear(self.width, self.seq_len * target_codebook_size, bias=True)
        self.mask_token_id = target_codebook_size
        self.target_codebook_size = target_codebook_size
        self.apply(self._init_weights)
        self.loss_fn = nn.CrossEntropyLoss(reduction="none")
        self.t_embedder = GaussianFourierEmbedding(self.width)
        self.adaln_before_head = FinalLayer(self.width, norm_layer)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Embedding):
            m.weight.data = nn.init.trunc_normal_(m.weight.data, mean=0.0, std=0.02)
        elif isinstance(m, (nn.LayerNorm, RMSNorm)):
            if hasattr(m, "bias") and m.bias is not None:
                nn.init.constant_(m.bias, 0)
            if m.weight is not None:
                nn.init.constant_(m.weight, 1.0)

    def _sample_timesteps(self, batch_size, device):
        z = torch.randn((batch_size,), device=device) * self.mask_logit_std + self.mask_logit_mean
        return torch.sigmoid(z)

    def _map_timesteps_to_mask_ratio(self, timesteps):
        mask_ratio = torch.clamp(1.0 - timesteps, min=1 / self.seq_len, max=1.0)
        return mask_ratio

    def masking_input_tokens(self, input_tokens):
        batch_size, seq_len = input_tokens.shape
        assert seq_len == self.seq_len, (
            f"Input tokens length {seq_len} does not match expected {self.seq_len}."
        )
        device = input_tokens.device
        timesteps = self._sample_timesteps(batch_size, device)
        mask_ratio = self._map_timesteps_to_mask_ratio(timesteps)
        num_token_masked = (seq_len * mask_ratio).round().clamp(min=1)
        batch_randperm = torch.rand(batch_size, seq_len, device=device).argsort(dim=-1)
        masks = batch_randperm < rearrange(num_token_masked, "b -> b 1")
        mask_token_fill = torch.full_like(input_tokens, self.mask_token_id)
        masked_tokens = torch.where(masks, mask_token_fill, input_tokens)
        return (masked_tokens, masks, mask_ratio)

    def forward_fn(self, masked_input_ids, conditions, mask_ratio):
        inputs = self.input_embed(masked_input_ids)
        inputs = rearrange(inputs, "b l c -> b (l c)")
        inputs = self.input_proj(inputs)
        t_emb = self.t_embedder(mask_ratio).unsqueeze(1)
        y_emb = conditions
        s = F.silu(t_emb + y_emb).squeeze(1)
        x = self.ln_pre(inputs)
        for i in range(self.num_layers):
            x = self.transformer[i](x, c=s)
        x = self.adaln_before_head(x, s)
        x = self.output_embed(x)
        x = rearrange(x, "b (s c) -> b s c", s=self.seq_len, c=self.target_codebook_size)
        return x

    def forward(self, target, conditions):
        masked_inputs, masks, mask_ratio = self.masking_input_tokens(target)
        predictions = self.forward_fn(masked_inputs, conditions, mask_ratio)
        with torch.autocast(device_type=predictions.device.type, enabled=False):
            loss = self.loss_fn(rearrange(predictions.float(), "b l c -> b c l"), target)
            masks = masks.to(loss).float()
            loss_weights = (1.0 - masks) * self.unmasked_loss_weight + masks
            loss = (loss * loss_weights).sum() / (loss_weights.sum() + 1e-08)
            return loss
