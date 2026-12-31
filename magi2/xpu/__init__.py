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
        self.lib.magi2_lock.restype = ctypes.c_void_p
        self.norm, self.swiglu7 = rms_norm, swiglu7

    def __call__(self, name, *args):
        """Tensors go as addresses, integers as C ints, on torch's current queue."""
        return getattr(self.lib, f"magi2_{name}")(ctypes.c_void_p(torch.xpu.current_stream().sycl_queue),
                                                  *(ctypes.c_void_p(a.data_ptr()) if torch.is_tensor(a) else a for a in args))

    def lock(self, size):
        """The address of page-locked RAM."""
        at = self("lock", ctypes.c_size_t(size))
        if not at:
            raise MemoryError(f"{size / 1e9:.1f} GB of RAM could not be page-locked; give the loader a smaller ram_gb")
        return at

    def unlock(self, at):
        self("unlock", ctypes.c_void_p(at))

    @staticmethod
    def shapes(tokens):
        """The parts that count and place want their counts in, the length of a head's plan."""
        return -(-tokens // 512), 256

    @staticmethod
    def rounded(x):
        """Where the INT8 form of x goes."""
        return torch.empty(x.shape, dtype=torch.int8, device="xpu")

    def attention(self, room):
        return Attention(room)


class Attention:
    """put() the tokens' q, k, v in pieces, then ready(), then run() for the tokens in pieces."""

    def __init__(self, room):
        """room: [tokens, HEADS * HEAD] bf16 to keep q in."""
        self.q = room.view(HEADS, len(room), HEAD)
        self.k, self.v = (torch.empty(KV_HEADS, len(room), HEAD, dtype=torch.bfloat16, device="xpu") for _ in range(2))

    def put(self, at, q, k, v, q_norm, k_norm, rope):
        """q, k, v: [n, heads * HEAD] bf16 of the tokens from `at` on; rope [n, 96] = sin, cos."""
        here = slice(at, at + len(q))
        self.q[:, here] = norm_rope(q.unflatten(1, (HEADS, HEAD)), q_norm, rope)
        self.k[:, here] = norm_rope(k.unflatten(1, (KV_HEADS, HEAD)), k_norm, rope)
        self.v[:, here] = v.unflatten(1, (KV_HEADS, HEAD)).transpose(0, 1)

    def ready(self):
        """After the last put()."""
        self.mean = self.k.float().mean(1, keepdim=True)
        self.k = (self.k - self.mean).bfloat16()

    def run(self, at, sinks, gate):
        """[n, HEADS * HEAD] bf16 for the n tokens from `at` on, times gate [n, HEADS]. sinks [HEADS]: the logit each head can
        attend to instead."""
        import auto_round_kernel

        q = self.q[:, at:at + len(gate)].contiguous()
        out, lse = auto_round_kernel.sagev1(q[None], self.k[None], self.v[None], enable_gqa=True, smooth_k=False, return_lse=True)
        return gated(out[0], lse[0], q, self.mean.repeat_interleave(HEADS // KV_HEADS, 0), sinks, gate)
