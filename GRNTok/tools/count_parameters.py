"""Count total parameters and active parameters per spatial routing path."""

import argparse
import json

import torch

from grntok.config import load_config
from grntok.model import GRNTok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configs", nargs="+")
    args = parser.parse_args()
    for path in args.configs:
        cfg = load_config(path)
        with torch.device("meta"):
            model = GRNTok(cfg.model)
        print(
            json.dumps(
                {
                    "config": path,
                    **model.parameter_counts(),
                    "bits_per_patch": cfg.model.bits_per_patch,
                    "bits_per_image": cfg.model.bits_per_image,
                }
            )
        )


if __name__ == "__main__":
    main()
