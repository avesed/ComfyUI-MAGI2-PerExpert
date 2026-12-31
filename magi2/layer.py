"""One layer: attention, then experts (layers 2-37) or a dense MLP. Tokens stay sorted by modality: video, audio, text."""
import math
from collections import defaultdict
from functools import partial

import torch
import torch.nn.functional as F
from safetensors import safe_open

from .card import DEVICE, card, kernels
from .experts import Bank, new
from .files import offsets

STREAMS, C, Q_HEADS, KV_HEADS, HEAD = 4, 6144, 64, 8, 128
PIECE = 8192  # tokens a linear layer takes at once
BF = torch.bfloat16
HALVES = {"attention": ("attention.", "mhc_attn."), "mlp": ("mlp.", "mhc_mlp.")}  # which weights come together; a dense
# layer's MLP comes as mlp0, mlp1, mlp2, a modality (0.6 GB) at a time


def pieces(sizes):
    """(first token, end, modality): at most PIECE tokens of one modality."""
    at, out = 0, []
    for m, n in enumerate(sizes):
        out += [(at + i, at + min(i + PIECE, n), m) for i in range(0, n, PIECE)]
        at += n
    return out


def merge(w, a, b):
    """The bf16 weight w plus the LoRA b @ a, in place."""
    for rows, part in zip(w.split(2048), b.split(2048)):
        rows.copy_(torch.addmm(rows.float(), part, a))


class Layer:
    def __init__(self, files, lora):
        """files: trunk, and experts of a routed layer. lora: name -> (A, B) of this layer's weights."""
        self.bank, self.lora, start = Bank(files[1]) if len(files) > 1 else None, lora, offsets(files[0])
        self.at, self.w, self.ready = defaultdict(dict), {}, {}
        with safe_open(files[0], "pt") as fh:
            for k in fh.keys():
                s, name = fh.get_slice(k), k.split(".", 3)[3]
                half = next(h for h, starts in HALVES.items() if name.startswith(starts))
                (rows, *rest), dtype = s.get_shape(), {"F32": torch.float32, "BF16": BF}[s.get_dtype()]
                split = 1 if self.bank or not name.startswith("mlp.") else 3
                for m in range(split):
                    at = start[k] + m * rows // split * math.prod(rest) * dtype.itemsize
                    self.at[half if split == 1 else f"mlp{m}"][name] = at, (rows // split, *rest), dtype

    def slot(self, half):
        """Card tensors for half the trunk of this layer or one of its kind."""
        return {k: new(*shape, dtype=dtype) for k, (_, shape, dtype) in self.at[half].items()}

    def fetch(self, half, data, copies, slot, after):
        """Copies half the trunk from its file's bytes into slot, once `after` has happened on the card. Without a slot it takes
        memory that queued work may still use, and waits for that."""
        w = self.w[half] = slot or self.slot(half)
        copies.wait_event(after if slot else card.current_stream().record_event())
        with card.stream(copies):
            for k, (at, _, dtype) in self.at[half].items():
                w[k].copy_(data[at:at + w[k].nbytes].view(dtype).view(w[k].shape), non_blocking=True)
            for k in self.lora.keys() & w.keys():
                a, b = (t.to(DEVICE, torch.float32) for t in self.lora[k])
                merge(w[k], a, b.chunk(3)[int(half[3])] if half[3:].isdigit() else b)
        self.ready[half] = copies.record_event()

    def weights(self, half):
        """name, modality -> weight. A weight with a row block per modality has three, any other one is for all."""
        card.current_stream().wait_event(self.ready[half])
        w, own = self.w.pop(half), ("mlp.pre_norm", "mlp.modality") if self.bank else ("attention.",)

        def get(name, m=None):
            t = w[f"{name}.weight" if f"{name}.weight" in w else name]
            return t if m is None or not name.startswith(own) else t.chunk(3)[m]
        return get

    def branch(self, s, sizes, w, name, fn):
        """The hyper-connection around fn: its input is mixed from the residual streams s, its output into them, in place."""
        run, x, gates, at = kernels(), new(len(s), C, dtype=BF), new(len(s), 32, dtype=torch.float32), 0
        proj, bias = F.pad(w(f"{name}.proj").view(-1, 24, STREAMS * C).transpose(1, 2), (0, 8)).contiguous(), F.pad(w(f"{name}.bias"), (0, 8))
        for p, n in zip(proj, sizes if len(proj) > 1 else [len(s)]):
            run("mix_in", s[at:], p, bias, x[at:], gates[at:], n)
            at += n
        run("mix_out", s, fn(x, sizes, w), gates, len(s))

    def attend(self, s, sizes, rope):
        def fn(x, sizes, w):
            run, gate = kernels(), new(len(x), Q_HEADS, dtype=torch.float32)
            attention = run.attention(len(x))
            for a, b, m in pieces(sizes):
                y = run.norm(x[a:b], w("attention.pre_norm", m))
                gate[a:b] = torch.sigmoid(F.linear(y.float(), w("attention.linear_g", m)))
                q, k, v = F.linear(y, w("attention.linear_qkv", m)).split([Q_HEADS * HEAD, KV_HEADS * HEAD, KV_HEADS * HEAD], 1)
                attention.put(a, q, k, v, w("attention.q_norm", m), w("attention.k_norm", m), rope[a:b])
            del y, q, k, v
            memory = x.untyped_storage()
            size = memory.nbytes()
            memory.resize_(0)  # room for the output
            out = attention.run(w("attention.sinks"), gate)
            del attention
            memory.resize_(size)
            for a, b, m in pieces(sizes):
                x[a:b] = F.linear(out[a:b], w("attention.linear_proj", m))
            return x
        self.branch(s, sizes, self.weights("attention"), "mhc_attn", fn)

    def feed(self, s, sizes, fetch):
        """fetch(part) brings a part of a dense layer's MLP."""
        self.branch(s, sizes, self.weights("mlp"), "mhc_mlp", self.routed if self.bank else partial(self.dense, fetch))

    def dense(self, fetch, x, sizes, _):
        run = kernels()
        for m, part in enumerate(x.split(sizes)):
            fetch(f"mlp{m}")
            w = self.weights(f"mlp{m}")
            for y in part.split(PIECE // 4):
                y.copy_(F.linear(run.swiglu7(F.linear(run.norm(y, w("mlp.pre_norm")), w("mlp.gate_up_proj"))), w("mlp.down_proj")))
            del w
        return x

    def routed(self, x, sizes, w):
        run, latent = kernels(), new(len(x), 8192, dtype=BF)
        for a, b, m in pieces(sizes):
            x[a:b] = run.norm(x[a:b], w("mlp.pre_norm", m))
            latent[a:b] = F.linear(x[a:b], w("mlp.split_linear"))
        latent = self.bank(latent, w("mlp.moe_mlp.router"), w("mlp.moe_mlp.router.expert_bias"))
        for a, b, m in pieces(sizes):
            y = F.linear(latent[a:b], w("mlp.merge_linear"))
            for kind in ("shared", "modality"):
                y += F.linear(run.swiglu7(F.linear(x[a:b], w(f"mlp.{kind}_gate_up_proj", m))), w(f"mlp.{kind}_down_proj", m))
            x[a:b] = y
        return x
