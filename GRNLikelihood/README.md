# Likelihood-based GRNs

| Configuration | Training images | Epochs | Global batch | IW samples |
|---|---:|---:|---:|---:|
| `configs/mnist.yaml` | 60,000 | 300 | 64 | 1000 |
| `configs/celebahq256.yaml` | 27,000 | 200 | 4 | 32 |

Training optimizes the negative ELBO with direct-probability straight-through
routing.

## Data preparation

```bash
grn-likelihood-prepare --dataset mnist --raw /data/MNIST/raw --output /data/grn/mnist
grn-likelihood-prepare --dataset celebahq256 --raw /data/celeba-tfr --output /data/grn/celebahq256
```

Prepared data use uint8 NHWC arrays named `train.npy` and `test.npy`. CelebA-HQ
preparation reads the Glow-style r08 TFRecords with the 27,000/3,000 split.
MNIST is padded to 32x32 and its likelihood excludes the padding. CelebA-HQ
pixels are reduced to 5 bits when read.

Additional datasets can use a custom YAML configuration and prepared `train.npy`
and `test.npy` arrays. The dataset name is a label; image dimensions, channels,
and likelihood are supplied by the configuration. Dataset lengths are read
from the arrays. The included
raw-data conversion commands cover MNIST and CelebA-HQ-256.

## Training

```bash
grn-likelihood-train --config configs/mnist.yaml --data /data/grn/mnist --output outputs/mnist

torchrun --standalone --nproc-per-node=4 -m grn_likelihood.train \
    --config configs/celebahq256.yaml --data /data/grn/celebahq256 \
    --output outputs/celebahq256 --micro-batch-size 1
```

Gradient accumulation preserves the configured global batch. `--resume` restores an
epoch-boundary `last.pt`; `--init-weights` loads model weights with a fresh
optimizer. Training does not read the test set.

## Evaluation and generation

```bash
grn-likelihood-evaluate --config configs/mnist.yaml \
    --checkpoint /weights/mnist.pt --data /data/grn/mnist \
    --output outputs/mnist_metrics.json --chunk 100

grn-likelihood-evaluate --config configs/celebahq256.yaml \
    --checkpoint /weights/celebahq256.pt --data /data/grn/celebahq256 \
    --output outputs/celebahq256_metrics.json --chunk 1

grn-likelihood-sample --checkpoint /weights/celebahq256.pt \
    --output outputs/hq_samples --num-images 64 --batch-size 1 --observation-noise
```

Evaluation reports NELBO, IW, and trajectory coding rate using EMA weights.
`--chunk` limits forward-pass memory without changing the number of importance
samples. Use a small chunk, such as 1, for CelebA-HQ. Checkpoints may contain
structured `config` fields or `H` model settings with matching `model`/`ema`
tensors. Generation displays selected-component means or Bernoulli probabilities
by default. `--observation-noise` samples observations at the configured pixel
precision; RGB channels condition on the preceding discrete channel values.
