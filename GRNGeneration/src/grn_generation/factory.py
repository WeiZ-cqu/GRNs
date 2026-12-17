"""Construct priors without renaming checkpoint parameters."""

from .config import ExperimentConfig


class Attributes(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error


def build_model(config: ExperimentConfig):
    m, t = config.model, config.training
    if m.kind == "maskgit":
        from .models.maskgit import DiscreteMaskGIT

        model = DiscreteMaskGIT(
            num_experts=m.experts,
            num_classes=m.num_classes,
            max_h=m.grid_size,
            max_w=m.grid_size,
            max_l=m.routing_layers,
            dim=m.width,
            n_heads=m.heads,
            depths=m.blocks,
        )
        model.class_dropout = t.class_dropout
        model.mask_time_power = t.mask_time_power
        return model

    from .models.bar import BAR

    native = Attributes(
        model=Attributes(
            vq_model=Attributes(token_size=m.routing_layers),
            generator=Attributes(
                hidden_size=m.width,
                num_hidden_layers=m.blocks,
                num_attention_heads=m.heads,
                image_seq_len=m.grid_size**2,
                target_codebook_size=m.experts,
                condition_num_classes=m.num_classes,
                repeat_class_condition=m.repeated_class_tokens,
                use_checkpoint=m.activation_checkpointing,
                dropout=0.0,
                attn_drop=0.0,
                mbm_head=Attributes(num_layers=m.head_blocks, width=m.head_width),
            ),
        )
    )
    model = BAR(native)
    model.lm_head.unmasked_loss_weight = t.bar_unmasked_loss_weight
    model.lm_head.mask_logit_mean = t.bar_mask_logit_mean
    model.lm_head.mask_logit_std = t.bar_mask_logit_std
    return model
