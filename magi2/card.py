"""The card that computes and MAGI-2's kernels on it."""
from functools import cache

import torch

DEVICE = "cuda" if torch.cuda.is_available() else "xpu"
card = getattr(torch, DEVICE)


@cache
def kernels():
    if DEVICE == "cuda":
        from .cuda import Kernels
    else:
        from .xpu import Kernels
    return Kernels()
