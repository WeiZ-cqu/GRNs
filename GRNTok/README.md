# GRNTok

The configurations `configs/imagenet1k_18bit.yaml` and
`configs/imagenet1k_36bit.yaml` define the ImageNet-1K tokenizers. Inputs have
256x256 resolution and a 16x16 token grid. Training uses a global batch of 624
and 150 epochs. Eight GPUs therefore use 78 images per GPU.

## Data

Arrange the 1,281,167 ImageNet-1K training images under `train/<class>/`.
Training uses random crops and horizontal flips.

## Training

```bash
torchrun --standalone --nproc-per-node=8 -m grntok.train   --config configs/imagenet1k_18bit.yaml   --data-root /data/imagenet --output outputs/grntok18
```

Select the 36-bit YAML and a separate output directory for that configuration.
The GPU count must divide the global batch. Each epoch saves `latest.pt`,
which can be loaded with `--resume` to continue training.

## Reconstruction

Pass the matching GRNTok YAML alongside a plain PyTorch state dictionary.
Full training checkpoints can also supply their own configuration. The
loader constructs the model from the configuration and checks every tensor
against the resulting architecture.

```bash
python -m grntok.reconstruct --config configs/imagenet1k_36bit.yaml \
    --checkpoint /weights/grntok36.pt --input /data/images \
    --output outputs/reconstructions
```

Reconstruction uses deterministic routing. The input is resized with bicubic
interpolation so its shorter side matches the model's image size, then
center-cropped to a square. The command saves a PNG and the corresponding
routing indices for each input.

## Exporting weights

Export a plain state dictionary from a full training checkpoint. Keep the full
checkpoint for training resumption.

```bash
python tools/convert_checkpoint.py --input outputs/grntok18/latest.pt \
    --output /weights/grntok18.pt
```

For split decoder, encoder, and routing-head weights
(`model.safetensors`, `model_1.safetensors`, and `model_2.safetensors`),
pass the source directory and the matching configuration.

```bash
python tools/convert_checkpoint.py --config configs/imagenet1k_18bit.yaml \
    --input /weights/split --output /weights/grntok18.pt
```
