"""The routed experts of a layer: their packed file in, x routed through them out. A head is copied while another computes."""
import json

import numpy as np
import torch
from safetensors import safe_open

from .card import DEVICE, card, kernels
from .files import offsets

HEADS, EXPERTS, TOPK, D, FF = 16, 256, 8, 512, 2048
SHAPE = {"w13": (2 * FF, D), "w2": (D, FF)}  # rows, columns of a matrix
CODES = ["fq1", "fq1p75", "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5"]  # as numbered in the kernels
STEP = np.array([0.10477741062641144, 0.16106264293193817, 0.06262242794036865, 0.06512732803821564, 0.14904826879501343,
                 0.14546477794647217, 0.060099419206380844, 0.06173849478363991])  # weight of one INT8 step
MATRIX = np.dtype([("words", "u8"), ("scale", "u8"), ("code", "i4"), ("step", "f4")])  # as in the kernels
PAD = 32       # rows the kernels may read past the end


def new(*shape, dtype=torch.int32):
    return torch.empty(shape, dtype=dtype, device=DEVICE)


class Bank:
    def __init__(self, path):
        at = offsets(path)
        with safe_open(path, "pt") as fh:
            assert json.loads(fh.metadata()["codes"]) == CODES
            code = {r: fh.get_tensor(f"{r}.code").numpy().reshape(HEADS, EXPERTS) for r in SHAPE}
            self.signs = {r: fh.get_tensor(f"{r}.sign_in") for r in SHAPE}
            words = {f"{r}.{CODES[c]}": 4 * int(np.prod(fh.get_slice(f"{r}.{CODES[c]}").get_shape()[1:]))
                     for r in SHAPE for c in np.unique(code[r])}  # bytes of one packed matrix
        self.pieces, self.offset = [], np.zeros((HEADS, 2, EXPERTS), MATRIX)  # pieces: (from, to, bytes) of each head
        for h in range(HEADS):
            size, pieces = 0, []
            for table, (r, (rows, _)) in zip(self.offset[h], SHAPE.items()):
                mine = code[r][h]
                table["code"], table["step"] = mine, STEP[mine]
                for c in np.unique(mine):
                    which, name = np.flatnonzero(mine == c), f"{r}.{CODES[c]}"
                    table["words"][which] = size + np.arange(len(which)) * words[name]
                    pieces.append((at[name] + int((code[r][:h] == c).sum()) * words[name], size, len(which) * words[name]))
                    size += pieces[-1][2]
                table["scale"] = size + np.arange(EXPERTS) * rows * 4
                pieces.append((at[f"{r}.s_row"] + h * EXPERTS * rows * 4, size, EXPERTS * rows * 4))
                size += pieces[-1][2]
            self.pieces.append(pieces)
        self.size = max(p[-1][1] + p[-1][2] for p in self.pieces)

    def bind(self, slots, copies):
        """slots: two card buffers that fit any head, copies: the stream for the copies; all layers share them."""
        self.slots, self.copies, table = slots, copies, self.offset.copy()
        for h in range(HEADS):
            for column in ("words", "scale"):
                table[h][column] += np.uint64(slots[h % 2].data_ptr())
        self.table = torch.from_numpy(table.view("u1").reshape(HEADS, 2, -1)).to(DEVICE)
        self.signs = {r: s.to(DEVICE) for r, s in self.signs.items()}

    def start(self, data):
        """Copies the first two heads; may be called while the card still computes something else."""
        self.data = data
        self.ready = [self.load(0), self.load(1)]

    def load(self, h):
        """Head h into the slot that head h - 2 has finished with."""
        self.copies.wait_event(card.current_stream().record_event())
        with card.stream(self.copies):
            for src, dst, n in self.pieces[h]:
                self.slots[h % 2][dst:dst + n].copy_(self.data[src:src + n], non_blocking=True)
        return self.copies.record_event()

    def route(self, x, router, bias):
        """Per head: plan (expert, first row, rows), and the token and weight of each row, and each token's rows."""
        run, tokens = kernels(), len(x)
        ids, prob = new(HEADS, tokens, TOPK), new(HEADS, tokens, TOPK, dtype=torch.float32)
        chunks, length = run.shapes(tokens)
        counts, plan = new(HEADS, chunks, EXPERTS).zero_(), new(HEADS, length, 3).zero_()
        order, weight, place = new(HEADS, tokens * TOPK), new(HEADS, tokens * TOPK, dtype=torch.float32), new(HEADS, tokens, TOPK)
        run("score", x, router, bias, ids, prob, tokens)
        run("count", ids, counts, tokens)
        run("plan", counts, plan, tokens, length)
        run("place", ids, prob, counts, order, weight, place, tokens)
        return plan, order, weight, place

    def __call__(self, x, router, bias):
        """x [tokens, HEADS * D] bf16 is overwritten with the result. After start()."""
        run, tokens = kernels(), len(x)
        most = 16384 if card.mem_get_info()[1] > 10e9 else 8192  # tokens whose rows are on the card at once
        part = -(-tokens // -(-tokens // most))
        rows = part * TOPK
        x = x.view(tokens, HEADS, D)
        router, bias = router.view(HEADS, EXPERTS, D).transpose(1, 2).contiguous(), bias.view(HEADS, EXPERTS)
        parts = [(at, len(p), *self.route(p, router, bias)) for at, p in zip(range(0, tokens, part), x.split(part))]
        a, scale = new(tokens, HEADS, D, dtype=torch.int8), new(tokens, HEADS, dtype=torch.float32)
        hidden, a2 = new(rows, FF, dtype=torch.bfloat16), new(rows, FF, dtype=torch.int8)
        scale2, y = new(rows + PAD, dtype=torch.float32), new(rows, D, dtype=torch.bfloat16)
        run("rotate", x, self.signs["w13"], a, scale, tokens)
        for h in range(HEADS):
            card.current_stream().wait_event(self.ready[h])
            for at, n, plan, order, weight, place in parts:
                run("gather", a[at:, h:], scale[at:, h:], order[h], a2, scale2, n * TOPK)
                run("gemm13", self.table[h, 0], plan[h], a2, scale2, hidden)
                run("rotate2", hidden, self.signs["w2"][h], weight[h], a2, scale2, n * TOPK)
                run("gemm2", self.table[h, 1], plan[h], a2, scale2, y)
                run("collect", y, place[h], x[at:, h:], n)
            if h + 2 < HEADS:
                self.ready.append(self.load(h + 2))
        self.data = None
        return x.view(tokens, -1)
