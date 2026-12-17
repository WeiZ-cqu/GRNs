"""Export a GRNTok state dictionary from a training checkpoint or split weights."""

import argparse
import re
from pathlib import Path

import torch
from safetensors.torch import load_file

from grntok import GRNTok, load_config
from grntok.pretrained import read_weights


def tensor_name(component: str, key: str, routed_layers: int) -> str | None:
    """Map source weights, omitting modules bypassed by encoder-directed routing."""
    if component == "router":
        key = key.replace("shared_trunk.", "projector.")
        key = key.replace(".mlp.0.", ".mlp.fc1.").replace(".mlp.3.", ".mlp.fc2.")
        return "encoder." + key
    if component == "decoder":
        if key == "route_input_embeddings" or re.match(r"blocks\.\d+\.moe\.router\.", key):
            return None
        if key == "pos_embed":
            return "decoder.initial_state"
        for source, target in (
            ("decoder.conv_out_1.", "image_head.residual."),
            ("decoder.conv_out_2.", "image_head.output."),
            ("decoder.conv_out.", "image_head.conv_in."),
            ("decoder.proj.", "image_head.proj."),
        ):
            if key.startswith(source):
                return "decoder." + target + key.removeprefix(source)
    else:
        key = key.replace("proj.proj.", "patch_embed.")
    norm = re.fullmatch(r"blocks\.(\d+)\.attn\.qk_norm\.(query|key)_norm\.scale", key)
    if norm:
        # Only the routed decoder blocks apply query and key normalization.
        if component == "encoder" or int(norm.group(1)) >= routed_layers:
            return None
        key = key.replace("attn.qk_norm.", "attn.")
    return component + "." + key.replace(".moe.", ".ffn.").replace(".mlp.", ".ffn.")


def convert(config, directory: Path) -> dict:
    with torch.device("meta"):
        model = GRNTok(config.model)
    state = {}
    for component, filename in (
        ("decoder", "model.safetensors"),
        ("encoder", "model_1.safetensors"),
        ("router", "model_2.safetensors"),
    ):
        for name, value in load_file(directory / filename).items():
            key = tensor_name(component, name, config.model.routed_layers)
            if key is None:
                continue
            if key in state:
                raise ValueError(f"Duplicate parameter: {key}")
            state[key] = value
    model.load_state_dict(state, strict=True, assign=True)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Matching GRNTok configuration")
    parser.add_argument(
        "--input", required=True, type=Path, help="Checkpoint file or split directory"
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.input.is_dir():
        if args.config is None:
            parser.error("Split weights require a matching --config.")
        state = convert(load_config(args.config), args.input)
    else:
        state, config, _ = read_weights(args.input, args.config)
        state = dict(state)
        with torch.device("meta"):
            model = GRNTok(config.model)
        model.load_state_dict(state, strict=True, assign=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as handle:
        torch.save(state, handle)
    print(f"Saved {len(state)} tensors to {args.output}")


if __name__ == "__main__":
    main()
