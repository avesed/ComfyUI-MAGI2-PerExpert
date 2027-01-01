"""One layer: attention, then experts (layers 2-37) or a dense MLP. Tokens stay sorted by modality: video, audio, text."""
import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn.functional as F
from safetensors import safe_open

from .card import DEVICE, card, kernels
from .experts import Bank, new
from .files import locked, offsets

STREAMS, C, Q_HEADS, KV_HEADS, HEAD = 4, 6144, 64, 8, 128
PIECE = 2048  # tokens on their way through a branch at once
SHARE = 512   # of them, for a thread of the CPU
BF = torch.bfloat16


def size(shape, dtype):
    """The bytes a tensor takes in a slot."""
    return -(-math.prod(shape) * dtype.itemsize // 256) * 256


def merge(w, a, b):
    """The bf16 weight w plus the LoRA b @ a, in place."""
    for rows, part in zip(w.split(2048), b.split(2048)):
        rows.copy_(torch.addmm(rows.float(), part, a))


def product(x, w):
    """x @ w.T, w from Layer.weights()."""
    return kernels().linear(kernels().int8(x), w) if isinstance(w, tuple) else F.linear(x, w)


class Streams:
    """The residual streams [tokens, STREAMS * C], on the card or in RAM. From RAM a piece of them is on the card only while a
    branch's output goes in and the next branch's input comes out, and travels while the card computes other pieces. Where the
    kernels have mix_cpu() it stays in RAM: only output and input travel, the CPU does the rest.
    x [tokens, C]: a branch's input (after wait()), then its output. wide [tokens, 8192]: room for the branches."""

    def __init__(self, sizes, weights, jumps, on_card):
        """weights: bytes that have to fit into wide. jumps: whether steps will jump over layers, see turn()."""
        self.pieces, self.video, tokens = [], sizes[0], 0
        for m, n in enumerate(sizes):
            self.pieces += [(a, min(a + PIECE, tokens + n), m) for a in range(tokens, tokens + n, PIECE)]
            tokens += n
        self.x, self.gates = new(tokens, C, dtype=BF), new(tokens, 32, dtype=torch.float32)
        self.wide = new(max(tokens, -(-weights // 16384)), 8192, dtype=BF)
        take = (lambda n: new(n, dtype=torch.uint8)) if on_card else locked
        self.all, self.kept = (take(self.bytes(sizes)).view(BF).view(tokens, -1) if on else None for on in (True, jumps))
        self.source, self.on_card = self.all, on_card
        if not on_card:
            self.slots, self.changes = ([new(PIECE, STREAMS * C, dtype=BF) for _ in range(3)] if on else None for on in (True, jumps))
            self.free = [card.current_stream().record_event()] * 3
            self.inward, self.outward = kernels().stream(), kernels().stream()
        self.cpu = None
        if not on_card and hasattr(kernels(), "mix_cpu"):
            self.cpu, self.watch, self.jobs = ThreadPoolExecutor(torch.get_num_threads()), ThreadPoolExecutor(1), {}
            self.room, self.held = (locked(tokens * C * 2).view(BF).view(tokens, C).zero_() for _ in range(2))
            self.room_gates, self.held_gates, self.late = torch.empty(tokens, 32), torch.empty(tokens, 32), False

    @staticmethod
    def bytes(sizes):
        return sum(sizes) * STREAMS * C * 2

    def split(self):
        """From here on turn("keep") measures the change."""
        self.kept, self.all = self.source, self.kept

    def load(self, a, b, k, jump):
        """The streams of the tokens a .. b, and with jump the kept change, on the card."""
        if self.on_card:
            s = self.all[a:b]
            return s if self.source is self.all else s.copy_(self.source[a:b]), jump and self.kept[a:b]
        self.inward.wait_event(self.free[k])
        with card.stream(self.inward):
            s = self.slots[k][:b - a].copy_(self.source[a:b], non_blocking=True)
            change = jump and self.changes[k][:b - a].copy_(self.kept[a:b], non_blocking=True)
        card.current_stream().wait_event(self.inward.record_event())
        return s, change

    def store(self, a, b, k, s, change):
        if self.on_card:
            return
        self.outward.wait_event(card.current_stream().record_event())
        with card.stream(self.outward):
            self.all[a:b].copy_(s, non_blocking=True)
            if change is not None:
                self.kept[a:b].copy_(change, non_blocking=True)
        self.free[k] = self.outward.record_event()

    def turn(self, j, mix=None, make=None, take=None, jump=None, hold=False):
        """The streams of piece j get the last branch's output, or make(streams, a, b, m) fills them. Then the next branch's
        input comes out of them - mix: see Layer.mix - or take(streams, a, b, m) reads them. jump "keep": their change since
        split() is kept; "add": it is added to them, in place of the layers between. hold: the card will soon wait for the input, so a CPU
        that mixes writes the streams only at the next turn."""
        if self.cpu:
            return self.turn_cpu(j, mix, make, take, jump, hold)
        (a, b, m), k, run, change = self.pieces[j], j % 3, kernels(), None
        x, gates = self.x[a:], self.gates[a:]
        if make:
            if not self.on_card:
                card.current_stream().wait_event(self.free[k])
            s = self.all[a:b] if self.on_card else self.slots[k][:b - a]
            make(s, a, b, m)
        else:
            s, change = self.load(a, b, k, jump)
            run("mix_out", s, x, gates, b - a)
            if jump == "add":
                s += change
            elif jump == "keep":
                torch.sub(s, change, out=change)
        if take:
            take(s, a, b, m)
        else:
            proj, bias = mix
            run("mix_in", s, proj[m % len(proj)], bias, x, gates, b - a)
        self.store(a, b, k, s, change if jump == "keep" else None)
        if j + 1 == len(self.pieces):
            self.source = self.all

    def turn_cpu(self, j, mix, make, take, jump, hold):
        (a, b, m), now = self.pieces[j], card.current_stream()
        source, streams, x, gates, held = self.source[a:b], self.all[a:b], self.room[a:b], self.room_gates[a:b], self.held[a:b]
        y, late = held if hold else x, held if self.late else None
        if make:
            s = self.slots[0][:b - a]
            make(s, a, b, m)
            source = streams.copy_(s)
            gates.zero_()[:, 8:24:5] = 1  # the streams as they are
        computed, change = now.record_event(), jump and self.kept[a:b]
        proj, bias = (None, None) if take else (mix[0][m % len(mix[0])], mix[1])

        def job(at):
            mine = lambda t: t if t is None else t[at:at + SHARE]
            kernels().mix_cpu(mine(source), None if hold else mine(streams), mine(change), jump == "add", mine(y), mine(gates), mine(late),
                              mine(self.held_gates[a:b]), mine(x), proj, bias, len(mine(source)))

        @torch.inference_mode()
        def send():
            if not make:
                computed.synchronize()  # a copy that waits for this itself would keep the copy engine from all others
                with card.stream(self.outward):
                    y.copy_(self.x[a:b], non_blocking=True)
                self.outward.record_event().synchronize()
            return [self.cpu.submit(job, at) for at in range(0, b - a, SHARE)]
        self.jobs[j] = self.watch.submit(send)  # one thread for all: a wait polls
        if j + 1 == len(self.pieces):
            self.source, self.late = self.source if hold else self.all, hold
            for i, piece in enumerate(self.pieces if take else []):
                self.mixed(i)
                take(self.load(*piece[:2], i % 3, None)[0], *piece)
                self.free[i % 3] = now.record_event()

    def mixed(self, j):
        for job in self.jobs.pop(j).result():
            job.result()

    def wait(self, j):
        """Before x of piece j is read for the first time after turn()."""
        if self.cpu:
            self.mixed(j)
            a, b, _ = self.pieces[j]
            with card.stream(self.inward):
                self.x[a:b].copy_(self.room[a:b], non_blocking=True)
            card.current_stream().wait_event(self.inward.record_event())


class Layer:
    def __init__(self, files, lora):
        """files: trunk, and experts of a routed layer. lora: name -> (A, B) of this layer's weights."""
        self.bank, self.lora, start = Bank(files[1]) if len(files) > 1 else None, lora, offsets(files[0])
        self.at, self.w, self.ready, self.small = defaultdict(dict), {}, {}, {}  # at: the weights that come to the card
        # together: "attention" and "mlp"; of a dense layer those of a modality at a time: attention0, attention1, ...
        with safe_open(files[0], "pt") as fh:
            for k in fh.keys():
                s, name = fh.get_slice(k), k.split(".", 3)[3]
                if name.startswith("mhc") or name == "attention.sinks":
                    t = fh.get_tensor(k)
                    if name.endswith("proj.weight"):  # for mix_in: [1 or modalities, STREAMS * C, 24]
                        t = t.view(-1, 24, STREAMS * C).transpose(1, 2)
                    if name.startswith("mhc"):
                        t = F.pad(t, (0, 8))
                    self.small[name] = locked(t.nbytes).view(t.dtype).view(t.shape).copy_(t)
                    continue
                (rows, *rest), dtype, split = s.get_shape(), {"F32": torch.float32, "BF16": BF}[s.get_dtype()], 1 if self.bank else 3
                for m in range(split):
                    at = start[k] + m * rows // split * math.prod(rest) * dtype.itemsize
                    self.at[name.split(".")[0] + ("" if self.bank else str(m))][name] = at, (rows // split, *rest), dtype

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
                merge(w[k], a, b if self.bank else b.chunk(3)[int(part[-1])])
        self.ready[part] = copies.record_event()

    def release(self):
        """Lets go of all large memory."""
        self.w.clear()
        if self.bank:
            self.bank.slots = self.bank.data = None

    def weights(self, part):
        """name, modality, rows -> weight, a matrix in INT8 as a pair if the card has a kernel for it. A weight with a row block per modality has
        three, any other one is for all."""
        card.current_stream().wait_event(self.ready[part])
        int8 = getattr(kernels(), "int8", None)
        w = {k: int8(t, 1) if int8 and t.dtype == BF and t.dim() == 2 else (t,) for k, t in self.w[part].items()}

        def get(name, m=None, rows=slice(None)):
            t = w[f"{name}.weight" if f"{name}.weight" in w else name]
            if self.bank and name.startswith(("mlp.pre_norm", "mlp.modality")):
                t = [x.chunk(3)[m] for x in t]
            t = tuple(x[rows] for x in t)
            return t if len(t) > 1 else t[0]
        return get

    def pieces(self, half, streams, fetch):
        """(number, first token, end, modality, weights) of every piece. fetch(part) brings a part of a dense
        layer's weights."""
        part, w = None, self.weights(half) if self.bank else None
        for j, (a, b, m) in enumerate(streams.pieces):
            if not self.bank and part != f"{half}{m}":
                self.w.pop(part, None)
                part = f"{half}{m}"
                fetch(part)
                w = self.weights(part)
            yield j, a, b, m, w
        self.w.pop(part, None)

    def mix(self, half, streams):
        """The weights with which the input of half this layer comes out of the streams: of each modality or of all, and the bias."""
        name = {"attention": "mhc_attn", "mlp": "mhc_mlp"}[half]
        return [self.small[f"{name}.{k}"] if streams.cpu else kernels().bring(self.small[f"{name}.{k}"]) for k in ("proj.weight", "bias")]

    def attend(self, streams, rope, fetch, done, share=0):
        """done(j) is called when piece j of the output is in streams.x. share: with it the video attends sparsely, see the kernels' run()."""
        run, x = kernels(), streams.x
        attention, both = run.attention(streams.wide[:len(x)]), Q_HEADS * HEAD
        for j, a, b, m, w in self.pieces("attention", streams, fetch):
            streams.wait(j)
            k, v = product(run.norm(x[a:b], w("attention.pre_norm", m)), w("attention.linear_qkv", m, slice(both, None))).chunk(2, 1)
            attention.put(a, k, v, w("attention.k_norm", m), rope[a:b])
        del k, v
        attention.ready()
        sinks = run.bring(self.small["attention.sinks"])
        for j, a, b, m, w in self.pieces("attention", streams, fetch):
            y = run.norm(x[a:b], w("attention.pre_norm", m))
            gate, q = torch.sigmoid(F.linear(y.float(), w("attention.linear_g", m))), product(y, w("attention.linear_qkv", m, slice(both)))
            sparse = {"video": streams.video, "share": share} if share and m == 0 else {}
            y = attention.run(q, w("attention.q_norm", m), rope[a:b], sinks, gate, **sparse)
            x[a:b] = product(y, w("attention.linear_proj", m))
            done(j)

    def feed(self, streams, fetch, done):
        """As attend()."""
        run, x = kernels(), streams.x
        if not self.bank:
            for j, a, b, m, w in self.pieces("mlp", streams, lambda part: fetch(part, streams.wide)):
                streams.wait(j)
                y = run.swiglu7(product(run.norm(x[a:b], w("mlp.pre_norm", m)), w("mlp.gate_up_proj", m)))
                x[a:b] = product(y, w("mlp.down_proj", m))
                done(j)
            return
        latent = streams.wide[:len(x)]
        for j, a, b, m, w in self.pieces("mlp", streams, fetch):
            streams.wait(j)
            x[a:b] = run.norm(x[a:b], w("mlp.pre_norm", m))
            latent[a:b] = product(x[a:b], w("mlp.split_linear"))
        latent = self.bank(latent, w("mlp.moe_mlp.router"), w("mlp.moe_mlp.router.expert_bias"))
        for j, a, b, m, w in self.pieces("mlp", streams, fetch):
            y = product(latent[a:b], w("mlp.merge_linear"))
            for kind in ("shared", "modality"):
                y += product(run.swiglu7(product(x[a:b], w(f"mlp.{kind}_gate_up_proj", m))), w(f"mlp.{kind}_down_proj", m))
            x[a:b] = y
            done(j)
