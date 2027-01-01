"""MAGI-2: text features and noise in, video and audio latents out."""
import hashlib
import math
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

from .card import DEVICE, card, kernels
from .experts import new
from .files import Shelf
from .layer import C, Layer, Streams
from .solver import SOLVERS

LAYERS, VIDEO, AUDIO = 40, 48, 64  # latent channels
TIME = 64                          # channels that carry the time
STRIDE = 4                         # frames per latent frame
AUDIO_FPS = 44100 / 1024
ROPE_AUDIO_FPS = 43.066             # rounded like this in training
SHIFT = {"video": 7.0, "audio": 3.0}
CHUNK = 512                        # tokens the adapters take at once


def latent_lengths(seconds, fps):
    """Latent frames of the video and of the audio."""
    tail = int(fps == 25)
    video = max(1, math.ceil((round(seconds * fps, 6) - 1 - tail) / STRIDE) + 1)
    return video, math.ceil((1 + STRIDE * (video - 1) + tail) / fps * AUDIO_FPS)


def noise(shape, seed, stream):
    digest = hashlib.sha256(f"{seed}:{stream}".encode()).digest()
    generator = torch.Generator().manual_seed(int.from_bytes(digest[:8], "little") & (1 << 63) - 1)
    return torch.randn(shape, generator=generator).to(DEVICE)


def cubes(grid, side=4):
    """The order that puts the video tokens of a side x side x side cube next to each other."""
    axes = torch.meshgrid(*(torch.arange(n) for n in grid), indexing="ij")
    key = 0
    for of in (lambda x: x // side, lambda x: x % side):
        for x, n in zip(axes, grid):
            key = key * (n // side + side) + of(x)
    return key.flatten().argsort().to(DEVICE)


def rotary(grid, audio, text, fps):
    """[tokens, 96]: sin and cos of 12 frequencies on 4 axes - order of the parts and words, time, height, width."""
    t, h, w = grid
    seconds = max((1 + (t - 1) * STRIDE) / fps, audio / ROPE_AUDIO_FPS)
    times = torch.cat([torch.zeros(1), 1 / fps + (seconds - 1 / fps) / max(t - 1, 1) * (torch.arange(t - 1) + 0.5)]) * 5
    centred = lambda n: torch.arange(n) - (n - 1) / 2
    position = torch.zeros(t * h * w + audio + text, 4)
    position[:t * h * w, 1:] = torch.cartesian_prod(times, centred(h), centred(w))
    position[t * h * w:][:audio, 0] = 1
    position[t * h * w:][:audio, 1] = (torch.arange(audio) + 0.5) * seconds / audio * 5
    position[t * h * w + audio:, 0] = 2 + torch.arange(text)
    angle = position[..., None] / 10000 ** (torch.arange(12) / 12)
    return torch.cat([angle.sin(), angle.cos()], 1).flatten(1).to(DEVICE)


def time_features(t):
    angle = t[:, None] * 1000 * torch.exp(-math.log(10000) * torch.arange(TIME // 2, device=t.device) / (TIME // 2))
    return torch.cat([angle.cos(), angle.sin()], -1)


class Magi2:
    def __init__(self, root, lora=None):
        """root: the folder with trunk/ and experts/. lora: a file."""
        root, loras = Path(root), [{} for _ in range(LAYERS)]
        if lora:
            tensors = load_file(lora)
            for k in tensors:
                if ".lora_A" in k:
                    layer, name = k.split("block.layers.")[1].split(".lora_A")[0].split(".", 1)
                    loras[int(layer)][f"{name}.weight"] = tensors[k], tensors[k.replace(".lora_A", ".lora_B")]
        self.adapters, self.stats = root / "trunk/trunk_adapters.safetensors", load_file(root / "audio_latent_stats.safetensors")
        self.paths = [[str(p) for p in (root / f"trunk/trunk_{i:02d}.safetensors", root / f"experts/layer_{i:02d}.safetensors") if p.exists()]
                      for i in range(LAYERS)]
        self.layers = [Layer(paths, lora) for paths, lora in zip(self.paths, loras)]

    @torch.inference_mode()
    def sample(self, text, grid, audio, fps, steps, seed, ram, first_frame=None, solver="unipc", cache=False, sparse=False, progress=lambda done, total: None):
        """text [words, 5120], grid: latent frames, height, width; first_frame [48, 1, height, width]; ram: bytes for the
        layers. solver: see solver.py; cache: with its jumps. sparse: all layers but the last, which needs them for the contrast, approximate the
        parts of the video that get little attention, in the first steps, which decide what is in the picture, fewer of them.
        progress(done, total) counts layers and may raise. Returns video [48, *grid] (mean 0, variance 1) and audio
        [audio, 64] (as its decoder wants it)."""
        sizes = [math.prod(grid), audio, len(text)]
        solver = SOLVERS[solver]
        jumps = solver.jumps(steps) if cache else set()
        need = Streams.bytes(sizes) * (2 if jumps else 1)
        card.empty_cache()
        on_card = card.mem_get_info()[0] > need + sum(sizes) * 28800 + 3.7e9  # the streams, the branches' rooms, all else
        need += sum(sizes) * C * 4 if hasattr(kernels(), "mix_cpu") else 0
        shelf = Shelf(self.paths, ram if on_card else ram - need)
        try:
            return self.denoise(shelf, sizes, text, grid, fps, steps, seed, first_frame, solver, jumps, sparse, on_card, progress)
        finally:
            card.synchronize()
            shelf.close()
            self.slots = None
            for v in self.layers:
                v.release()

    def denoise(self, shelf, sizes, text, grid, fps, steps, seed, first_frame, solver, jumps, sparse, on_card, progress):
        routed = [v for v in self.layers if v.bank]
        self.slots = {half: routed[0].slot(half) for half in ("attention", "mlp")}
        self.copies, heads = kernels().stream(), [new(max(v.bank.size for v in routed), dtype=torch.uint8) for _ in range(2)]
        for v in routed:
            v.bank.bind(heads, self.copies)
        with safe_open(self.adapters, "pt", DEVICE) as fh:
            words = F.linear(text.to(DEVICE, torch.float32), fh.get_tensor("pre_adapter.text_embedder.weight"), fh.get_tensor("pre_adapter.text_embedder.bias"))
            adapters = {k.split("_adapter.")[1]: fh.get_tensor(k) for k in fh.keys() if "text" not in k}
        rope, starts, order = rotary(grid, *sizes[1:], fps), (0, sizes[0], sum(sizes[:2])), cubes(grid)
        rope[:sizes[0]] = rope[order]
        streams = Streams(sizes, self.layers[0].bytes("mlp0"), bool(jumps), on_card)
        video, audio = noise((VIDEO, *grid), seed, "base_video"), noise((sizes[1], AUDIO), seed, "base_audio")
        if first_frame is not None:
            first_frame = first_frame.to(DEVICE, torch.float32)
        t = solver.times(steps)
        solvers = {k: solver(s * t / (1 + (s - 1) * t)) for k, s in SHIFT.items()}
        for step in range(steps):
            t = torch.zeros(sum(sizes), device=DEVICE)
            t[:sizes[0]], t[sizes[0]:sizes[0] + sizes[1]] = (v.sigmas[step] for v in solvers.values())
            if first_frame is not None:  # held clean
                video[:, :1] = first_frame
                t[:sizes[0]][order < grid[1] * grid[2]] = 0
            rows, change = (video.flatten(1).T[order], audio, words), (new(sizes[0], VIDEO, dtype=torch.float32), torch.empty_like(audio))

            def make(s, a, b, m):
                part = rows[m][a - starts[m]:b - starts[m]]
                name = ("video", "audio", None)[m]
                for at in range(0, b - a, CHUNK):
                    p = part[at:at + CHUNK]
                    s[at:at + CHUNK] = F.linear(p, adapters[f"{name}_embedder.weight"], adapters[f"{name}_embedder.bias"]) if name else p
                s[:, :TIME] = time_features(t[a:b])

            def take(s, a, b, m):
                if m < 2:
                    for at in range(0, b - a, CHUNK):
                        p, first = s[at:at + CHUNK].float(), a - starts[m] + at
                        change[m][first:first + len(p)] = F.linear(p * torch.rsqrt(p.square().mean(-1, keepdim=True) + 1e-6),
                                                                   adapters[f"final_linear_{('video', 'audio')[m]}.weight"])
            jump = "add" if step in jumps else "keep" if step + 1 in jumps else None
            share = (0.002 if step < steps * 3 / 8 else 0.01) if sparse else 0
            self.run(shelf, streams, make, take, rope, jump, share, lambda layer: progress(step * LAYERS + layer, steps * LAYERS))
            video = solvers["video"].step(step, video, change[0][order.argsort()].T.view_as(video))
            audio = solvers["audio"].step(step, audio, change[1])
        if first_frame is not None:
            video[:, :1] = first_frame
        return video.cpu(), audio.cpu() * self.stats["std"] + self.stats["mean"]

    def run(self, shelf, streams, make, take, rope, jump, share, progress):
        """All layers, or with jump "add" only the dense ones. make, take and jump: see Streams.turn. Weights are copied while
        the card computes with the ones before."""
        now = lambda: card.current_stream().record_event()

        def fetch(i, half, after):
            """after: when the layer before is done with the slot."""
            if self.layers[i].bank:
                self.layers[i].fetch(half, shelf.get(i)[0], self.copies, self.slots[half], after)

        def bring(i, part, memory=None):
            """Of a dense layer. What is queued may still use the memory."""
            self.layers[i].fetch(part, shelf.get(i)[0], self.copies, self.layers[i].slot(part, memory), now())

        before, mix = now(), self.layers[0].mix("attention", streams)
        for j in range(len(streams.pieces)):
            streams.turn(j, mix, make=make)
        order = [i for i, v in enumerate(self.layers) if jump != "add" or not v.bank]
        for i, following in zip(order, order[1:] + [None]):
            layer, end, mix = self.layers[i], now(), self.layers[i].mix("mlp", streams)

            def attended(j):
                if j == 0:  # not before the attention has its input, which takes the same way
                    fetch(i, "mlp", end)
                    if layer.bank:
                        layer.bank.start(shelf.get(i)[1])
                streams.turn(j, mix=mix)
            layer.attend(streams, rope, partial(bring, i), attended, share if i < LAYERS - 1 else 0)
            free = now()
            if following is None:
                done = partial(streams.turn, take=take)
            else:
                done = partial(streams.turn, mix=self.layers[following].mix("attention", streams), jump=jump if following == LAYERS - 2 else None, hold=not jump)
            layer.feed(streams, partial(bring, i), done)
            if jump == "keep" and i == 1:
                streams.split()
            shelf.used(i, self.copies.record_event())
            before.synchronize()  # the card is at most a layer behind
            before = end
            progress(i + 1)
            if following is not None:
                fetch(following, "attention", free)
