"""MAGI-2's kernels on the Arc B580 (Xe2): libmagi2_experts.so, built by build.sh."""
import ctypes
import weakref
from pathlib import Path

import torch

HEADS, HEAD, KV_HEADS = 64, 128, 8  # attention
BLOCK, GROUP, TEAM = 64, 512, 128   # as in attention.cpp, TEAM in queries


class Stream(torch.xpu.Stream):
    """A stream for copies, whose waits and events leave the computing engine alone."""

    def wait_event(self, event):
        with torch.xpu.stream(self):
            self.run("wait", self.room, ctypes.c_void_p(event.sycl_event))

    def record_event(self):
        return Copied(self)


class Copied:
    """The end of the copies that a Stream has so far, used like an event of PyTorch."""

    def __init__(self, stream):
        self.run = stream.run
        with torch.xpu.stream(stream):
            self.sycl_event = self.run("mark", stream.room)
        weakref.finalize(self, self.run.lib.magi2_drop, ctypes.c_void_p(self.sycl_event))

    def wait(self, stream):
        with torch.xpu.stream(stream):
            self.run("after", ctypes.c_void_p(self.sycl_event))

    def synchronize(self):
        self.run.lib.magi2_sync(ctypes.c_void_p(self.sycl_event))


class Kernels:
    def __init__(self):
        self.lib = ctypes.CDLL(str(Path(__file__).parent / "libmagi2_experts.so"))
        self.lib.magi2_lock.restype = self.lib.magi2_mark.restype = ctypes.c_void_p
        torch.backends.mkldnn.deterministic = True  # the same seed gives the same clip
        self.signs = {}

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

    def mix_cpu(self, source, streams, change, add, y, gates, late, late_gates, x, proj, bias, tokens):
        """See streams.cpp. All tensors are in RAM."""
        self.lib.magi2_mix_cpu(*(a if a is None or isinstance(a, int) else ctypes.c_void_p(a.data_ptr()) for a in
                                 (source, streams, change, int(add), y, gates, late, late_gates, x, proj, bias, tokens)))

    @staticmethod
    def shapes(tokens):
        """The parts that count and place want their counts in, the length of a head's plan."""
        return -(-tokens // 512), 256

    @staticmethod
    def rounded(x):
        """Where the INT8 form of x goes."""
        return torch.empty(x.shape, dtype=torch.int8, device="xpu")

    def norm(self, x, w):
        out = torch.empty_like(x)
        self("rms_norm", x, w, out, len(x))
        return out

    def swiglu7(self, x):
        out = x.new_empty(len(x), x.shape[1] // 2)
        self("swiglu", x, out, len(x), out.shape[1])
        return out

    def int8(self, x, tiled=0):
        """x [n, K] bf16 -> INT8 for linear(), the weights tiled, and the scale of every row."""
        if x.shape[1] not in self.signs:
            self.signs[x.shape[1]] = torch.randint(-2 ** 31, 2 ** 31, (x.shape[1] // 32,), generator=torch.Generator().manual_seed(0)).to("xpu", torch.int32)
        out, scale = torch.empty(x.shape, dtype=torch.int8, device="xpu"), torch.empty(len(x), device="xpu")
        self("to_int8", x, self.signs[x.shape[1]], out, scale, *x.shape, tiled)
        return out, scale

    def linear(self, x, w):
        """x and w: see int8()."""
        out = torch.empty(len(x[0]), len(w[0]), dtype=torch.bfloat16, device="xpu")
        self("linear", *x, *w, out, *x[0].shape, len(w[0]))
        return out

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
        self.run_kernel("rope", k.contiguous(), k_norm, rope, self.k[:, at:], len(k), KV_HEADS, self.k.shape[1])
        self.v[:, at:at + len(k)] = v.unflatten(1, (KV_HEADS, HEAD)).transpose(0, 1)

    def ready(self):
        """After the last put(): INT8 keys and values in the order of attention.cpp's tile(); k less its mean, v relative to the largest value
        of every channel."""
        self.mean = self.k.mean(1, keepdim=True, dtype=torch.float32)
        self.k -= self.mean
        tokens = self.k.shape[1]
        blocks = -(-tokens // BLOCK)
        self.k8, self.v8 = torch.empty(2, KV_HEADS, blocks, BLOCK * HEAD, dtype=torch.int8, device="xpu")
        self.k_scale, self.v_scale = torch.empty(KV_HEADS, blocks, device="xpu"), self.v.abs().amax(1).float().clamp_(min=1e-8) / 127
        for h in range(KV_HEADS):
            self.v[h] /= self.v_scale[h]
            k, v = (torch.nn.functional.pad(x[h], (0, 0, 0, -tokens % BLOCK)).view(blocks, BLOCK, HEAD) for x in (self.k, self.v))
            self.k_scale[h] = k.abs().amax((1, 2)).float().clamp_(min=1e-8) / 127
            k, v = (x.round_().to(torch.int8) for x in (k / self.k_scale[h, :, None, None], v.float()))
            self.k8[h] = k.view(blocks, 4, 16, 4, 8, 4).permute(0, 1, 3, 4, 2, 5).flatten(1)
            self.v8[h] = v.view(blocks, 2, 8, 4, 8, 16).permute(0, 4, 1, 2, 5, 3).flatten(1)

    def run(self, q, q_norm, rope, sinks, gate, video=0, share=0):
        """[n, HEADS * HEAD] bf16 for q [n, HEADS * HEAD] bf16, times gate [n, HEADS]. sinks [HEADS]: the logit each head can
        attend to instead. Of the first `video` keys, blocks with less than this share of the attention of 128 queries count through
        one virtual key each; share 0: none."""
        rows, tokens = len(q), self.k.shape[1]
        q, raw, out = q.new_empty(HEADS, rows, HEAD), q, q.new_empty(rows, HEADS, HEAD)
        self.run_kernel("rope", raw, q_norm, rope, q, rows, HEADS, rows)
        near_k = near_v = near_scale = bias = level = self.wanted = None
        if share:
            middle = torch.stack([part.mean(1, dtype=torch.float32) for part in q.split(GROUP, 1)], 1)  # [HEADS, groups, HEAD]
            scale = middle.abs().amax(-1, keepdim=True).clamp_(min=1e-30) / 127
            n, blocks, video = HEADS // KV_HEADS * middle.shape[1], self.k_scale.shape[1], video // BLOCK
            width = -(-blocks // BLOCK) * BLOCK
            near_k, near_v = torch.empty(2, KV_HEADS, n, width, HEAD, dtype=torch.int8, device="xpu")
            near_scale, (total, bias) = self.k_scale.amax(1), torch.full((2, KV_HEADS, n, width), -1e30, device="xpu")
            self.run_kernel("glance", (middle / scale).round_().to(torch.int8), scale, self.k8, self.k_scale, self.v8, near_k, near_v, near_scale, total, bias,
                            n, blocks, width)
            level, block = total.amax(-1), torch.arange(width, device="xpu").view(-1, 16)
            always = (((block >= video) & (block < blocks)) << block % 16).sum(1, dtype=torch.int32)
            self.wanted = always.repeat(HEADS, -(-rows // TEAM), 1)
            self.run_kernel("choose", q, near_k, near_scale, bias, level, self.mean, sinks, self.wanted, HEADS, rows, width // BLOCK, round(share * 1e6))
        self.run_kernel("near", q, self.k8, self.k_scale, self.v8, self.v_scale, near_k, near_v, near_scale, bias, level, self.wanted, self.mean, sinks, gate,
                        out, HEADS, rows, tokens)
        return out.flatten(1)
