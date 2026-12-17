"""Adapted from BAR; see LICENSES/BAR-Apache-2.0.txt and THIRD_PARTY_NOTICES.md."""

import math

import torch
import torch.nn as nn
from einops import rearrange

from .bar_blocks import Block, RMSNorm, init_weights
from .bar_head import MaskBitModelingHead
from .bar_rope import VisionRotaryEmbeddingFast


def build_causal_mask(seq_length):
    mask = torch.empty(seq_length, seq_length)
    mask.fill_(float("-inf"))
    mask.triu_(1)
    return mask


class BAR(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        embed_dim = config.model.generator.hidden_size
        depth = config.model.generator.num_hidden_layers
        num_heads = config.model.generator.num_attention_heads
        self.num_heads = num_heads
        mlp_ratio = 4.0
        self.original_image_seq_len = config.model.generator.image_seq_len
        self.patch_size = config.model.generator.get("patch_size", 1)
        self.patch_size_sq = self.patch_size**2
        if self.original_image_seq_len % self.patch_size_sq != 0:
            raise ValueError(
                f"image_seq_len {self.original_image_seq_len} must be divisible by patch_size^2 ({self.patch_size_sq})."
            )
        latent_height = config.model.generator.get("latent_height", None)
        latent_width = config.model.generator.get("latent_width", None)
        if latent_height is None or latent_width is None:
            sqrt_len = int(math.sqrt(self.original_image_seq_len))
            if sqrt_len * sqrt_len != self.original_image_seq_len:
                raise ValueError(
                    "patch_size requires image_seq_len to form a square grid when latent_height/latent_width are not provided."
                )
            latent_height = sqrt_len
            latent_width = sqrt_len
        elif latent_height * latent_width != self.original_image_seq_len:
            raise ValueError(
                f"latent_height ({latent_height}) * latent_width ({latent_width}) must equal image_seq_len ({self.original_image_seq_len})."
            )
        if latent_height % self.patch_size != 0 or latent_width % self.patch_size != 0:
            raise ValueError("latent grid dimensions must be divisible by patch_size.")
        self.latent_height = latent_height
        self.latent_width = latent_width
        self.image_seq_len = self.original_image_seq_len // self.patch_size_sq
        target_codebook_size = config.model.generator.target_codebook_size
        condition_num_classes = config.model.generator.condition_num_classes
        generator_config = config.model.generator
        self.repeat_class_condition = generator_config.get("repeat_class_condition", 32)
        self.dropout = generator_config.get("dropout", 0.0)
        self.attn_drop = generator_config.get("attn_drop", 0.0)
        norm_layer = RMSNorm
        head_dim = embed_dim // num_heads
        spatial_size = int(math.sqrt(self.image_seq_len))
        assert spatial_size * spatial_size == self.image_seq_len, (
            f"image_seq_len must be a perfect square for RoPE, got {self.image_seq_len}"
        )
        half_head_dim = head_dim // 2
        rope = VisionRotaryEmbeddingFast(
            dim=half_head_dim,
            pt_seq_len=spatial_size,
            freqs_for="lang",
            num_cls_token=1 + self.repeat_class_condition,
        )
        self.cls_token = nn.init.trunc_normal_(
            nn.Parameter(torch.zeros(1, 1, embed_dim)), 0.0, 0.02
        )
        self.blocks = nn.ModuleList(
            [
                Block(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=True,
                    qk_norm=True,
                    proj_drop=self.dropout,
                    attn_drop=self.attn_drop,
                    norm_layer=norm_layer,
                    use_swiglu=True,
                    use_adaln=True,
                    rope=rope,
                    target_aware_rope=True,
                )
                for i in range(depth)
            ]
        )
        self.pos_embed = nn.init.trunc_normal_(
            nn.Parameter(torch.zeros(1, self.image_seq_len + 128, embed_dim)), 0.0, 0.02
        )
        self.target_aware_pos_embed = nn.init.trunc_normal_(
            nn.Parameter(torch.zeros(1, self.image_seq_len + 128, embed_dim)), 0.0, 0.02
        )
        self.norm = norm_layer(embed_dim)
        self.base_vq_split_channel = config.model.vq_model.token_size
        self.vq_split_channel = self.base_vq_split_channel * self.patch_size_sq
        mbm_head_config = config.model.generator.mbm_head
        self.lm_head = MaskBitModelingHead(
            target_codebook_size=target_codebook_size,
            num_layers=mbm_head_config.get("num_layers", 3),
            width=mbm_head_config.get("width", 2048),
            seq_len=self.vq_split_channel,
        )
        self.latent_condition_proj = nn.Linear(embed_dim, self.lm_head.width)
        self.condition_num_classes = condition_num_classes
        self.target_codebook_size = target_codebook_size
        self.none_condition_id = self.condition_num_classes + self.target_codebook_size + 1
        self.use_checkpoint = config.model.generator.get("use_checkpoint", False)
        self.random_ratio = 0.0
        self.embeddings = nn.Embedding(
            target_codebook_size + 1 + condition_num_classes + 1, embed_dim
        )
        self.input_embeddings = nn.Embedding(
            target_codebook_size + 1, math.ceil(embed_dim / self.vq_split_channel)
        )
        self.input_merge = nn.Linear(
            math.ceil(embed_dim / self.vq_split_channel) * self.vq_split_channel,
            embed_dim,
            bias=True,
        )
        self.timesteps_embeddings = nn.init.trunc_normal_(
            nn.Parameter(torch.zeros(1, self.image_seq_len + 100, embed_dim)), 0.0, 0.02
        )
        max_seq_len = self.image_seq_len + 128
        causal_mask = build_causal_mask(max_seq_len)
        self.register_buffer("causal_mask", causal_mask, persistent=False)
        self.apply(init_weights)
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
        for block in self.lm_head.transformer:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.lm_head.adaln_before_head.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.lm_head.adaln_before_head.adaLN_modulation[-1].bias, 0)

    def enable_kv_cache(self):
        for block in self.blocks:
            block.attn.kv_cache = True
            block.attn.reset_kv_cache()

    def disable_kv_cache(self):
        for block in self.blocks:
            block.attn.kv_cache = False
            block.attn.reset_kv_cache()

    def sample_orders(self, x, random_ratio=None):
        if random_ratio is None:
            random_ratio = self.random_ratio
        batch_size = x.shape[0]
        device = x.device
        raster_orders = (
            torch.arange(self.image_seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
        )
        random_logits = torch.rand(batch_size, self.image_seq_len, device=device)
        random_orders = torch.argsort(random_logits, dim=-1)
        random_mask = (torch.rand(batch_size, 1, device=device) < random_ratio).expand(
            -1, self.image_seq_len
        )
        return torch.where(random_mask, random_orders, raster_orders)

    def set_random_ratio(self, new_ratio):
        self.random_ratio = new_ratio

    def get_raster_orders(self, x):
        batch_size = x.shape[0]
        raster_orders = (
            torch.arange(self.image_seq_len, device=x.device).unsqueeze(0).expand(batch_size, -1)
        )
        return raster_orders

    def shuffle(self, x, orders):
        batch_size, seq_len = x.shape[:2]
        batch_indices = torch.arange(batch_size, device=x.device).unsqueeze(1).expand(-1, seq_len)
        shuffled_x = x[batch_indices, orders]
        return shuffled_x

    def unshuffle(self, shuffled_x, orders):
        batch_size, seq_len = shuffled_x.shape[:2]
        batch_indices = (
            torch.arange(batch_size, device=shuffled_x.device).unsqueeze(1).expand(-1, seq_len)
        )
        unshuffled_x = torch.zeros_like(shuffled_x)
        unshuffled_x[batch_indices, orders] = shuffled_x
        return unshuffled_x

    def _downsample_tokens(self, tokens):
        if self.patch_size == 1:
            return tokens
        sh = sw = self.patch_size
        h = self.latent_height // sh
        w = self.latent_width // sw
        return rearrange(tokens, "b (h sh w sw) n -> b (h w) (sh sw n)", h=h, w=w, sh=sh, sw=sw)

    def _upsample_tokens(self, tokens):
        if self.patch_size == 1:
            return tokens
        sh = sw = self.patch_size
        h = self.latent_height // sh
        w = self.latent_width // sw
        return rearrange(tokens, "b (h w) (sh sw n) -> b (h sh w sw) n", h=h, w=w, sh=sh, sw=sw)

    def preprocess_condition(self, condition, cond_drop_prob=0.0):
        drop_label_mask = torch.rand_like(condition, dtype=torch.float) < cond_drop_prob
        condition = condition + self.target_codebook_size + 1
        condition[drop_label_mask] = self.none_condition_id
        return condition

    def get_none_condition(self, condition):
        return torch.full_like(condition, self.none_condition_id)

    def forward(self, input_ids, condition, random_ratio=None, orders=None):
        if orders is None:
            if random_ratio is None:
                random_ratio = self.random_ratio
            orders = self.sample_orders(input_ids, random_ratio=random_ratio)
        return self.forward_fn(input_ids, condition, orders)

    def embed_input_ids(self, input_ids):
        input_embed = self.input_embeddings(input_ids)
        input_embed = rearrange(input_embed, "b l n c -> b l (n c)")
        input_embed = self.input_merge(input_embed)
        return input_embed

    def forward_fn(
        self, input_ids, condition, orders=None, is_sampling=False, apply_generator_downsample=None
    ):
        if apply_generator_downsample is None:
            apply_generator_downsample = not is_sampling
        if apply_generator_downsample and self.patch_size > 1:
            input_ids = input_ids.reshape(
                input_ids.shape[0], self.original_image_seq_len, self.base_vq_split_channel
            )
            input_ids = self._downsample_tokens(input_ids)
        else:
            input_ids = input_ids.reshape(input_ids.shape[0], -1, self.vq_split_channel)
        if orders is None:
            orders = self.get_raster_orders(input_ids)
        labels = input_ids.clone()
        condition_token = self.embeddings(condition)
        input_embed = self.embed_input_ids(input_ids)
        repeated_condition_token = condition_token.unsqueeze(1).repeat(
            1, self.repeat_class_condition, 1
        )
        embeddings = torch.cat([repeated_condition_token, input_embed], dim=1)
        pos_embed = self.pos_embed.repeat(input_ids.shape[0], 1, 1)
        prefix = 1 + self.repeat_class_condition
        pos_embed_prefix = pos_embed[:, :prefix]
        pos_embed_postfix = self.shuffle(pos_embed[:, prefix : prefix + self.image_seq_len], orders)
        target_aware_pos_embed = self.target_aware_pos_embed.repeat(input_ids.shape[0], 1, 1)
        batch_size = input_ids.shape[0]
        target_orders = torch.cat([orders[:, 1:], orders[:, -1:]], dim=1)
        target_aware_pos_embed_shuffled = self.shuffle(
            target_aware_pos_embed[:, prefix : prefix + self.image_seq_len], target_orders
        )
        first_target_embed = (
            target_aware_pos_embed[
                torch.arange(batch_size, device=orders.device), orders[:, 0] + prefix
            ]
            .unsqueeze(1)
            .expand(-1, prefix, -1)
        )
        target_aware_pos_embed_full = torch.cat(
            [first_target_embed, target_aware_pos_embed_shuffled], dim=1
        )
        if not is_sampling:
            labels = self.shuffle(labels, orders)
            embeddings = torch.cat(
                [
                    embeddings[:, : self.repeat_class_condition],
                    self.shuffle(embeddings[:, self.repeat_class_condition :], orders),
                ],
                dim=1,
            )
        cls_tokens = self.cls_token.expand(embeddings.shape[0], -1, -1)
        x = torch.cat((cls_tokens, embeddings), dim=1)
        x = x + torch.cat([pos_embed_prefix, pos_embed_postfix], dim=1)[:, : x.shape[1]]
        x = x + target_aware_pos_embed_full[:, : x.shape[1]]
        time_embeddings = self.timesteps_embeddings[:, : x.shape[1]]
        condition_token_with_time = condition_token.unsqueeze(1) + time_embeddings
        seq_len = x.shape[1]
        attn_mask = self.causal_mask[:seq_len, :seq_len]
        if orders is not None:
            batch_size = x.shape[0]
            rope_order_full = torch.cat(
                [
                    torch.arange(prefix, device=orders.device).unsqueeze(0).expand(batch_size, -1),
                    orders + prefix,
                ],
                dim=1,
            )
            rope_order = rope_order_full[:, :seq_len]
            prefix_targets = (orders[:, 0:1] + prefix).expand(-1, prefix)
            shuffled_targets = torch.cat([orders[:, 1:], orders[:, -1:]], dim=1) + prefix
            target_rope_order_full = torch.cat([prefix_targets, shuffled_targets], dim=1)
            target_rope_order = target_rope_order_full[:, :seq_len]
        else:
            rope_order = None
            target_rope_order = None
        if self.blocks[0].attn.kv_cache and self.blocks[0].attn.k_cache is not None:
            x = x[:, -1:]
            condition_token_with_time = condition_token_with_time[:, -1:]
            attn_mask = None
            if rope_order is not None:
                rope_order = rope_order[:, -1:]
            if target_rope_order is not None:
                target_rope_order = target_rope_order[:, -1:]
        for idx, blk in enumerate(self.blocks):
            if self.use_checkpoint:
                x = torch.utils.checkpoint.checkpoint(
                    blk.forward,
                    x,
                    attn_mask,
                    condition_token_with_time,
                    rope_order,
                    target_rope_order,
                    use_reentrant=False,
                )
            else:
                x = blk(
                    x,
                    attn_mask=attn_mask,
                    c=condition_token_with_time,
                    rope_order=rope_order,
                    target_rope_order=target_rope_order,
                )
        if not self.blocks[0].attn.kv_cache:
            x = x[:, prefix - 1 :]
            condition_token_with_time = condition_token_with_time[:, prefix - 1 :]
        x = self.norm(x)
        x = self.latent_condition_proj(x)
        if is_sampling:
            return x
        else:
            x = x[:, :-1]
            target = labels.reshape(-1, self.vq_split_channel)
            conditions = x.reshape(-1, 1, self.lm_head.width)
            loss = self.lm_head(target=target, conditions=conditions)
            return loss
