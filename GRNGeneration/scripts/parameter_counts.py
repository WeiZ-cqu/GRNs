"""Count complete priors without allocating real parameter storage."""

import argparse
import json

import torch

from grn_generation.config import load_config
from grn_generation.factory import build_model

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("configs", nargs="+")
args = parser.parse_args()
for path in args.configs:
    config = load_config(path)
    with torch.device("meta"):
        model = build_model(config)
    print(
        json.dumps(
            {
                "kind": config.model.kind,
                "parameters": sum(p.numel() for p in model.parameters()),
                "trainable_parameters": sum(
                    p.numel() for p in model.parameters() if p.requires_grad
                ),
            }
        )
    )
