"""MAGI-2's kernels on the Arc B580 (Xe2): libmagi2_experts.so, built by build.sh, and Intel's INT8 attention."""
import ctypes
import math
from pathlib import Path

import torch

HEADS, HEAD, KV_HEADS = 64, 128, 8  # attention
BLOCK, GROUP, TEAM = 64, 512, 128   # as in attention.cpp, TEAM in queries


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


class Stream(torch.xpu.Stream):
    """A stream for copies, whose waits leave the computing engine alone."""

    def wait_event(self, event):
        with torch.xpu.stream(self):
            self.run("wait", self.room, ctypes.c_void_p(event.sycl_event))


class Kernels:
    TOGETHER = 2  # pieces that attention takes at once: Intel's kernel prepares all keys at every call

    def __init__(self):
        self.lib = ctypes.CDLL(str(Path(__file__).parent / "libmagi2_experts.so"))
        self.lib.magi2_lock.restype = ctypes.c_void_p
        self.norm, self.swiglu7 = rms_norm, swiglu7
        torch.backends.mkldnn.deterministic = True  # the same seed gives the same clip

    def __call__(self, name, *args):
        """Tensors go as addresses, integers as C ints, on torch's current queue."""
        return getattr(self.lib, f"magi2_{name}")(ctypes.c_void_p(torch.xpu.current_stream().sycl_queue),
                                                  *(ctypes.c_void_p(a.data_ptr()) if torch.is_tensor(a) else a for a in args))

    def stream(self):
        stream = Stream()
        stream.run, stream.room = self, torch.empty(128, dtype=torch.uint8, device="xpu")
        return stream

    def bring(self, x):
        """x, floats in page-locked RAM, on the card."""
        y = torch.empty(x.shape, device="xpu")
        self("bring", x, y, x.numel())
        return y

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
        return Attention(self, room)


class Attention:
    """put() the tokens' k and v in pieces, then ready(), then run() for the q of the tokens in pieces."""

    def __init__(self, run, room):
        """room: [tokens, HEADS * HEAD] bf16 to keep k and v in."""
        self.run_kernel = run
        self.k, self.v = room.flatten()[:2 * KV_HEADS * len(room) * HEAD].view(2, KV_HEADS, len(room), HEAD)

    def put(self, at, k, v, k_norm, rope):
        """k, v: [n, KV_HEADS * HEAD] bf16 of the tokens from `at` on; rope [n, 96] = sin, cos."""
        self.k[:, at:at + len(k)] = norm_rope(k.unflatten(1, (KV_HEADS, HEAD)), k_norm, rope)
        self.v[:, at:at + len(k)] = v.unflatten(1, (KV_HEADS, HEAD)).transpose(0, 1)

    def ready(self):
        """After the last put()."""
        self.mean = self.k.mean(1, keepdim=True, dtype=torch.float32)
        self.k -= self.mean

    def ready_sparse(self):
        """After ready() for run_sparse(): INT8 keys."""
        tokens = self.k.shape[1]
        self.k8, scales = torch.empty(self.k.shape, dtype=torch.int8, device="xpu"), []
        for k, k8 in zip(self.k, self.k8):
            k = torch.nn.functional.pad(k, (0, 0, 0, -tokens % BLOCK)).view(-1, BLOCK, HEAD)
            scales.append(k.abs().amax((1, 2)).float().clamp_(min=1e-8) / 127)
            k8.copy_((k / scales[-1][:, None, None]).round_().view(-1, HEAD)[:tokens])
        self.k_scale = torch.stack(scales)

    def run_sparse(self, q, q_norm, rope, sinks, gate, video, share):
        """As run(). Of the first `video` keys, blocks with less than this share of the attention of 128 queries count through one
        virtual key each."""
        rows, tokens = len(q), self.k.shape[1]
        q = norm_rope(q.unflatten(1, (HEADS, HEAD)), q_norm, rope).contiguous()
        middle = torch.stack([part.mean(1, dtype=torch.float32) for part in q.split(GROUP, 1)], 1).bfloat16()  # [HEADS, groups, HEAD]
        teams, n, blocks = -(-rows // TEAM), HEADS // KV_HEADS * middle.shape[1], -(-tokens // BLOCK)
        near_k, near_v = q.new_empty(2, KV_HEADS, n, blocks, HEAD)
        total, bias = torch.full((2, KV_HEADS, n, -(-blocks // 16) * 16), -1e30, device="xpu")
        self.run_kernel("glance", middle, self.k, self.v, near_k, near_v, total, bias, n, tokens, total.shape[-1])
        top = total.amax(-1)
        bias -= top[..., None]
        out, self.count = q.new_empty(rows, HEADS, HEAD), torch.empty(HEADS, teams, dtype=torch.int32, device="xpu")
        self.run_kernel("attend", q, self.k8, self.k_scale, self.v, near_k, near_v, bias, top, self.mean, sinks, gate, out, self.count,
                        HEADS, rows, tokens, video // BLOCK, round(share * 1e6))
        return out.flatten(1)

    def run(self, q, q_norm, rope, sinks, gate):
        """[n, HEADS * HEAD] bf16 for q [n, HEADS * HEAD] bf16, times gate [n, HEADS]. sinks [HEADS]: the logit each head can
        attend to instead."""
        import auto_round_kernel

        q = norm_rope(q.unflatten(1, (HEADS, HEAD)), q_norm, rope).contiguous()
        out, lse = auto_round_kernel.sagev1(q[None], self.k[None], self.v[None], enable_gqa=True, smooth_k=False, return_lse=True)
        return gated(out[0], lse[0], q, self.mean.repeat_interleave(HEADS // KV_HEADS, 0), sinks, gate)
