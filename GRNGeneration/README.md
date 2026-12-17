# MaskGIT and BAR Generation

`configs/maskgit36.yaml` and `configs/bar36.yaml` define priors for a 16x16 spatial
grid with twelve eight-way routing decisions per location. Training uses 800
MaskGIT epochs and 400 BAR epochs. Global batches are 1536 and 2052, respectively.

## Routing-code extraction

Use the companion GRNTok package with a 36-bit state dictionary or training checkpoint.
ImageNet train and validation images must be arranged in matching class folders.

```bash
grn-gen-extract --imagenet /data/imagenet --tokenizer /weights/grntok36.pt \
    --tokenizer-config ../GRNTok/configs/imagenet1k_36bit.yaml \
    --output /data/grntok36_codes --with-flips --batch-size 8
```

Training code extraction uses deterministic routing on 256x256 center crops
after bicubic resizing of the short edge to 256. BAR also uses flipped images.
Use `--tokenizer-config` for the tokenizer architecture and `--config` for the generation settings.
Routing dimensions and the cache dtype are determined by the tokenizer configuration.

## Training

```bash
torchrun --standalone --nproc-per-node=3 -m grn_generation.train   --config configs/maskgit36.yaml --cache /data/grntok36_codes   --output outputs/maskgit36 --micro-batch-size 8

torchrun --standalone --nproc-per-node=3 -m grn_generation.train   --config configs/bar36.yaml --cache /data/grntok36_codes   --output outputs/bar36 --micro-batch-size 19
```

Gradient accumulation preserves the configured global batch. `--resume` restores
`latest.pt`; `--init-weights` initializes model weights with fresh optimization.

## Sampling

```bash
grn-gen-sample --config configs/maskgit36.yaml \
    --checkpoint /weights/maskgit36.safetensors --tokenizer /weights/grntok36.pt \
    --tokenizer-config ../GRNTok/configs/imagenet1k_36bit.yaml \
    --output outputs/maskgit_samples --num-images 50000 --batch-size 32 --seed 48103
```

MaskGIT uses `original_adaptive` by default. Select a different mode with
`--cfg-mode` or set `sampling.cfg_mode` in `configs/maskgit36.yaml`.

| Mode | Steps | Sampling and guidance |
|---|---:|---|
| `original_adaptive` | 116 | Three stages with CFG 1, per-image adaptive CFG, and CFG 2 |
| `fixed` | 116 | The same three stages with fixed CFG scales 1, 3, and 2 |
| `baseline` | 64 | Single-stage confidence selection with a cosine mask schedule and a cosine CFG ramp from 1 toward 3.5 |

Both stagewise modes use 31 random-order, 21 confidence-ordered, and 64
random-order iterations. Adaptive guidance selects a scale in [1, 16] for
each image at the first confidence step using a KL budget of 0.04 and
reuses it throughout that stage. For the baseline, add `--cfg-mode baseline`
and choose a fresh output directory. Its Gumbel noise scale decreases
linearly from 12 toward zero. Token temperature is 1 in all three modes.

The example uses the MaskGIT sampling seed and batch size. Each batch adds
its first sample index to the seed. The last batch is padded to the full
batch size and only the requested samples are saved.

For BAR, select `configs/bar36.yaml` and the BAR checkpoint. BAR uses 256 spatial
updates, twelve masked-head iterations per position, and linear CFG from 1
toward 4.5. Without `--class-id`, 50,000 samples contain 50 images per class.
