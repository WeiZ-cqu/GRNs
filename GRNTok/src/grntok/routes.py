"""Collision-free keys for discrete routing trajectories."""

import numpy as np
import torch


def pack_routes(routes: torch.Tensor, experts: int) -> np.ndarray:
    """Encode the last dimension as mixed-radix integers or fixed-width byte keys.

    Trajectories fitting in uint64 use integer keys. Larger code spaces use
    byte keys that retain every index and support NumPy sorting and uniqueness.
    """
    if routes.ndim < 1 or routes.shape[-1] < 1:
        raise ValueError("Routes must have a nonempty layer dimension.")
    if routes.dtype not in {torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64}:
        raise TypeError("Routing indices must have an integer dtype.")
    indices = routes.detach().to(device="cpu", dtype=torch.int64).numpy()
    if indices.size and (indices.min() < 0 or indices.max() >= experts):
        raise ValueError("A route index lies outside its expert bank.")
    layers = indices.shape[-1]
    if experts**layers <= 2**64:
        packed = np.zeros(indices.shape[:-1], dtype=np.uint64)
        for layer in range(layers):
            packed += indices[..., layer].astype(np.uint64) * np.uint64(experts**layer)
        return packed
    dtype = next(
        dtype
        for dtype in (np.uint8, np.uint16, np.uint32, np.uint64)
        if experts - 1 <= np.iinfo(dtype).max
    )
    values = np.ascontiguousarray(indices, dtype=dtype)
    keys = np.dtype((np.void, layers * values.dtype.itemsize))
    return values.view(keys).reshape(indices.shape[:-1])
