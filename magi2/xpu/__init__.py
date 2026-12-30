"""MAGI-2's kernels on the Arc B580 (Xe2): libmagi2_experts.so, built from experts.cpp by build.sh, and Intel's INT8 attention."""
import ctypes
import math
from pathlib import Path

import torch

HEADS, HEAD, KV_HEADS = 64, 128, 8  # attention


@torch.compile(dynamic=True)
def rms_norm(x, w):
    x = x.float()
    return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * w).bfloat16()


@torch.compile(dynamic=True)
def swiglu7(x):
    g, u = x.float().chunk(2, -1)
    g = g.clamp(max=7.0)
    return (g * torch.sigmoid(1.702 * g) * (u.clamp(-7.0, 7.0) + 1)).bfloat16()


@torch.compile(dynamic=True)
def norm_rope(x, w, rope):
    """[n, heads, HEAD] -> [heads, n, HEAD]: RMS norm of each head, then the rotation of its first 96 channels."""
    x = x.float()
    x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * w
    sin, cos = rope[:, None].chunk(2, -1)
    a, b, rest = x.split([48, 48, 32], -1)
    return torch.cat([a * cos - b * sin, b * cos + a * sin, rest], -1).bfloat16().transpose(0, 1)


@torch.compile(dynamic=True)
def gated(out, lse, q, mean, sinks, gate):
    """[heads, n, HEAD] -> [n, heads * HEAD]: times gate and what the sink leaves; lse in log2, from keys without their mean."""
    lse = lse.float() * math.log(2) + (q.float() * mean).sum(-1) / math.sqrt(HEAD)
    return (out.float() * (torch.sigmoid(lse - sinks[:, None]) * gate.T)[..., None]).transpose(0, 1).flatten(1).bfloat16()


class Kernels:
    def __init__(self):
        self.lib = ctypes.CDLL(str(Path(__file__).parent / "libmagi2_experts.so"))
        self.norm, self.swiglu7 = rms_norm, swiglu7

    def __call__(self, name, *args):
        """Tensors go as addresses, integers as C ints, on torch's current queue."""
        queue = ctypes.c_void_p(torch.xpu.current_stream().sycl_queue)
        getattr(self.lib, f"magi2_{name}")(queue, *(ctypes.c_void_p(a.data_ptr()) if torch.is_tensor(a) else a for a in args))

    @staticmethod
    def shapes(tokens):
        """The parts that count and place want their counts in, the length of a head's plan."""
        return -(-tokens // 512), 256

    def attention(self, tokens):
        return Attention(tokens)


class Attention:
    """put() the tokens' q, k, v in pieces, then run()."""

    def __init__(self, tokens):
        self.q, self.k, self.v = (torch.empty(heads, tokens, HEAD, dtype=torch.bfloat16, device="xpu") for heads in (HEADS, KV_HEADS, KV_HEADS))

    def put(self, at, q, k, v, q_norm, k_norm, rope):
        """q, k, v: [n, heads * HEAD] bf16 of the tokens from `at` on; rope [n, 96] = sin, cos."""
        here = slice(at, at + len(q))
        self.q[:, here] = norm_rope(q.unflatten(1, (HEADS, HEAD)), q_norm, rope)
        self.k[:, here] = norm_rope(k.unflatten(1, (KV_HEADS, HEAD)), k_norm, rope)
        self.v[:, here] = v.unflatten(1, (KV_HEADS, HEAD)).transpose(0, 1)

    def run(self, sinks, gate):
        """[tokens, HEADS * HEAD] bf16, times gate [tokens, HEADS]. sinks [HEADS]: the logit each head can attend to instead."""
        import auto_round_kernel

        mean = self.k.float().mean(1, keepdim=True)
        self.k = (self.k - mean).bfloat16()
        out, lse = auto_round_kernel.sagev1(self.q[None], self.k[None], self.v[None], enable_gqa=True, smooth_k=False, return_lse=True)
        self.k = self.v = None
        return gated(out[0], lse[0], self.q, mean.repeat_interleave(HEADS // KV_HEADS, 0), sinks, gate)
