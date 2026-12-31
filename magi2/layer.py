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
PIECE = 4096  # tokens a linear layer takes at once
BF = torch.bfloat16
HALVES = {"attention": ("attention.", "mhc_attn."), "mlp": ("mlp.", "mhc_mlp.")}  # which weights come together. Of a
# dense layer's, those of each modality come on their own when it is their turn: attention0, attention1, ...


def room(tokens, weights):
    """The two large buffers that all layers share: a branch's input and output; and the queries, keys and values, the experts'
    tokens or a dense layer's MLP weights (bytes)."""
    return new(tokens, C, dtype=BF), new(max(tokens, -(-weights // 16384)), 8192, dtype=BF)


def size(shape, dtype):
    """The bytes a tensor takes in a slot."""
    return -(-math.prod(shape) * dtype.itemsize // 256) * 256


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
                split = 1 if self.bank or name.startswith("mhc") or name == "attention.sinks" else 3
                for m in range(split):
                    at = start[k] + m * rows // split * math.prod(rest) * dtype.itemsize
                    self.at[half if split == 1 else f"{half}{m}"][name] = at, (rows // split, *rest), dtype

    def bytes(self, part):
        return sum(size(shape, dtype) for _, shape, dtype in self.at[part].values())

    def slot(self, part, memory=None):
        """Card tensors for a part of the trunk of this layer or one of its kind. memory: a tensor to put them in."""
        memory, at, slot = new(self.bytes(part), dtype=torch.uint8) if memory is None else memory.view(torch.uint8).flatten(), 0, {}
        for k, (_, shape, dtype) in self.at[part].items():
            slot[k] = memory[at:at + math.prod(shape) * dtype.itemsize].view(dtype).view(shape)
            at += size(shape, dtype)
        return slot

    def fetch(self, part, data, copies, slot, after):
        """Copies a part of the trunk from its file's bytes into slot, once `after` has happened on the card."""
        w = self.w[part] = slot
        copies.wait_event(after)
        with card.stream(copies):
            for k, (at, _, dtype) in self.at[part].items():
                w[k].copy_(data[at:at + w[k].nbytes].view(dtype).view(w[k].shape), non_blocking=True)
            for k in self.lora.keys() & w.keys():
                a, b = (t.to(DEVICE, torch.float32) for t in self.lora[k])
                merge(w[k], a, b.chunk(3)[int(part[-1])] if part[-1].isdigit() else b)
        self.ready[part] = copies.record_event()

    def release(self):
        """Lets go of all large memory."""
        self.w.clear()
        if self.bank:
            self.bank.slots = self.bank.data = None

    def weights(self, half):
        """name, modality -> weight. A weight with a row block per modality has three, any other one is for all."""
        card.current_stream().wait_event(self.ready[half])

        def get(name, m=None):
            w = self.w[half]
            t = w[f"{name}.weight" if f"{name}.weight" in w else name]
            own = self.bank and name.startswith(("mlp.pre_norm", "mlp.modality"))
            return t.chunk(3)[m] if own else t
        return get

    def pieces(self, half, sizes, fetch):
        """(first token, end, modality, weights): at most PIECE tokens of one modality."""
        at, w = 0, self.weights(half)
        for m, n in enumerate(sizes):
            if not self.bank:
                fetch(f"{half}{m}")
                w = self.weights(f"{half}{m}")
            for i in range(0, n, PIECE):
                yield at + i, at + min(i + PIECE, n), m, w
            self.w.pop(f"{half}{m}", None)
            at += n

    def branch(self, s, sizes, half, name, fn, x):
        """The hyper-connection around fn: its input x is mixed from the residual streams s, its output into them, in place."""
        run, w, gates, at = kernels(), self.weights(half), new(len(s), 32, dtype=torch.float32), 0
        proj, bias = F.pad(w(f"{name}.proj").view(-1, 24, STREAMS * C).transpose(1, 2), (0, 8)).contiguous(), F.pad(w(f"{name}.bias"), (0, 8))
        for p, n in zip(proj, sizes if len(proj) > 1 else [len(s)]):
            run("mix_in", s[at:], p, bias, x[at:], gates[at:], n)
            at += n
        fn(x)
        run("mix_out", s, x, gates, len(s))
        del self.w[half]

    def attend(self, s, sizes, rope, room, fetch):
        """room: see room(). fetch(part, memory) brings a part of a dense layer's weights."""
        def fn(x):
            run, gate = kernels(), new(len(x), Q_HEADS, dtype=torch.float32)
            attention = run.attention(room[1][:len(x)])
            for a, b, m, w in self.pieces("attention", sizes, fetch):
                y = run.norm(x[a:b], w("attention.pre_norm", m))
                gate[a:b] = torch.sigmoid(F.linear(y.float(), w("attention.linear_g", m)))
                q, k, v = F.linear(y, w("attention.linear_qkv", m)).split([Q_HEADS * HEAD, KV_HEADS * HEAD, KV_HEADS * HEAD], 1)
                attention.put(a, q, k, v, w("attention.q_norm", m), w("attention.k_norm", m), rope[a:b])
            del y, q, k, v
            attention.ready()
            sinks = self.weights("attention")("attention.sinks")
            for a, b, m, w in self.pieces("attention", sizes, fetch):
                x[a:b] = F.linear(attention.run(a, sinks, gate[a:b]), w("attention.linear_proj", m))
        self.branch(s, sizes, "attention", "mhc_attn", fn, room[0])

    def feed(self, s, sizes, room, fetch):
        fn = self.routed if self.bank else self.dense
        self.branch(s, sizes, "mlp", "mhc_mlp", partial(fn, sizes, partial(fetch, memory=room[1]), room[1][:len(s)]), room[0])

    def dense(self, sizes, fetch, _, x):
        run = kernels()
        for a, b, m, w in self.pieces("mlp", sizes, fetch):
            for y in x[a:b].split(PIECE // 2):
                y.copy_(F.linear(run.swiglu7(F.linear(run.norm(y, w("mlp.pre_norm", m)), w("mlp.gate_up_proj", m))), w("mlp.down_proj", m)))

    def routed(self, sizes, fetch, latent, x):
        run = kernels()
        for a, b, m, w in self.pieces("mlp", sizes, fetch):
            x[a:b] = run.norm(x[a:b], w("mlp.pre_norm", m))
            latent[a:b] = F.linear(x[a:b], w("mlp.split_linear"))
        latent = self.bank(latent, w("mlp.moe_mlp.router"), w("mlp.moe_mlp.router.expert_bias"))
        for a, b, m, w in self.pieces("mlp", sizes, fetch):
            y = F.linear(latent[a:b], w("mlp.merge_linear"))
            for kind in ("shared", "modality"):
                y += F.linear(run.swiglu7(F.linear(x[a:b], w(f"mlp.{kind}_gate_up_proj", m))), w(f"mlp.{kind}_down_proj", m))
            x[a:b] = y
