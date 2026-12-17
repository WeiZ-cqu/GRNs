"""The fixed-rate objective: L1, VGG LPIPS, hinge GAN, and pairwise MI."""

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.distributed.nn.functional import all_reduce
from torch.nn import functional as F


def pairwise_mutual_information(probabilities: Tensor, synchronize: bool = True) -> Tensor:
    """MI of soft routing distributions aggregated over images and locations.

    This is marginal MI, not conditional MI given an image. Layer pairs are
    weighted uniformly and logarithms are natural. Differentiable reductions
    make the statistic cover the global batch under DistributedDataParallel.
    """
    if probabilities.ndim != 4:
        raise ValueError("Expected probabilities with shape (B, N, L, K).")
    layers = probabilities.shape[-2]
    if layers < 2:
        return probabilities.sum() * 0.0
    with torch.autocast(device_type=probabilities.device.type, enabled=False):
        p = probabilities.float().flatten(0, 1)
        first, second = torch.triu_indices(layers, layers, offset=1, device=p.device)
        joint = torch.bmm(p[:, first].permute(1, 2, 0), p[:, second].permute(1, 0, 2))
        if synchronize and dist.is_available() and dist.is_initialized():
            joint = all_reduce(joint, op=dist.ReduceOp.SUM)
        joint = joint / joint.sum((-1, -2), keepdim=True).clamp_min(1e-12)
        left = joint.sum(-1, keepdim=True)
        right = joint.sum(-2, keepdim=True)
        ratio = (
            joint.clamp_min(1e-12).log()
            - left.clamp_min(1e-12).log()
            - right.clamp_min(1e-12).log()
        )
        return (joint * ratio).sum((-1, -2)).mean()


def hinge_discriminator_loss(real: Tensor, fake: Tensor) -> Tensor:
    return 0.5 * (F.relu(1.0 - real).mean() + F.relu(1.0 + fake).mean())


def hinge_generator_loss(fake: Tensor) -> Tensor:
    return -fake.mean()


class VGGPerceptualLoss(nn.Module):
    """Frozen, calibrated LPIPS-VGG; image arguments are in [-1, 1]."""

    def __init__(self):
        super().__init__()
        import lpips

        self.network = lpips.LPIPS(net="vgg", version="0.1", verbose=False).eval()
        self.network.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(False)
        return self

    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        with torch.autocast(device_type=prediction.device.type, enabled=False):
            return self.network(prediction.float(), target.float()).mean()
