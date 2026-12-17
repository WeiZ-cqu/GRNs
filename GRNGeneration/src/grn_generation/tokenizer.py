"""Frozen tokenizer interface shared with the GRNTok package."""

import torch


def load_tokenizer(path, device, config_path=None):
    try:
        from grntok import load_pretrained
    except ImportError as error:
        raise ImportError(
            "Install the companion GRNTok package to encode or decode images."
        ) from error
    model, config, _ = load_pretrained(path, device, config_path)
    model.data_config = config.data
    return model


@torch.inference_mode()
def decode_images(tokenizer, codes):
    from .data import denormalize

    return denormalize(tokenizer.decode(codes.long()), tokenizer.data_config)
