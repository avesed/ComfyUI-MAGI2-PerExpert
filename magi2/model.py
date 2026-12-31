"""MAGI-2: text features and noise in, video and audio latents out."""
import hashlib
import math
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

from .card import DEVICE, card
from .experts import new
from .files import Shelf
from .layer import BF, C, STREAMS, Layer, room

LAYERS, VIDEO, AUDIO = 40, 48, 64  # latent channels
TIME = 64                          # channels that carry the time
STRIDE = 4                         # frames per latent frame
AUDIO_FPS = 44100 / 1024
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


def rotary(grid, audio, text, fps):
    """[tokens, 96]: sin and cos of 12 frequencies on 4 axes - order of the parts and words, time, height, width."""
    t, h, w = grid
    seconds = max((1 + (t - 1) * STRIDE) / fps, audio / AUDIO_FPS)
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
    def sample(self, text, grid, audio, fps, steps, seed, ram, first_frame=None, progress=lambda done, total: None):
        """text [words, 5120], grid: latent frames, height, width; first_frame [48, 1, height, width]; ram: bytes for the
        layers. progress(done, total) counts layers and may raise. Returns video [48, *grid] (mean 0,
        variance 1) and audio [audio, 64] (as its decoder wants it)."""
        shelf = Shelf(self.paths, ram)
        try:
            return self.denoise(shelf, text, grid, audio, fps, steps, seed, first_frame, progress)
        finally:
            card.synchronize()
            shelf.close()
            self.slots = self.room = None
            for v in self.layers:
                v.release()

    def denoise(self, shelf, text, grid, audio_len, fps, steps, seed, first_frame, progress):
        routed = [v for v in self.layers if v.bank]
        self.slots = {half: routed[0].slot(half) for half in ("attention", "mlp")}
        self.copies, heads = card.Stream(), [new(max(v.bank.size for v in routed), dtype=torch.uint8) for _ in range(2)]
        for v in routed:
            v.bank.bind(heads, self.copies)
        with safe_open(self.adapters, "pt", DEVICE) as fh:
            words = F.linear(text.to(DEVICE, torch.float32), fh.get_tensor("pre_adapter.text_embedder.weight"), fh.get_tensor("pre_adapter.text_embedder.bias"))
            adapters = {k.split("_adapter.")[1]: fh.get_tensor(k) for k in fh.keys() if "text" not in k}
        sizes, rope = [math.prod(grid), audio_len, len(words)], rotary(grid, audio_len, len(words), fps)
        self.room, s = room(sum(sizes), self.layers[0].bytes("mlp0")), new(sum(sizes), STREAMS * C, dtype=BF)
        video, audio = noise((VIDEO, *grid), seed, "base_video"), noise((audio_len, AUDIO), seed, "base_audio")
        if first_frame is not None:
            first_frame = first_frame.to(DEVICE, torch.float32)
        times = {k: s * t / (1 + (s - 1) * t) for k, s in SHIFT.items() for t in [torch.linspace(1, 0, steps + 1)]}
        for step in range(steps):
            t = torch.zeros(sum(sizes), device=DEVICE)
            t[:sizes[0]], t[sizes[0]:sizes[0] + audio_len] = times["video"][step], times["audio"][step]
            if first_frame is not None:  # held clean
                video[:, :1] = first_frame
                t[:grid[1] * grid[2]] = 0
            at = 0
            for rows, name in ((video.flatten(1).T, "video"), (audio, "audio")):
                for part in rows.split(CHUNK):
                    s[at:at + len(part)] = F.linear(part, adapters[f"{name}_embedder.weight"], adapters[f"{name}_embedder.bias"])
                    at += len(part)
            s[at:] = words
            s[:, :TIME] = time_features(t)
            self.run(shelf, s, sizes, rope, lambda layer: progress(step * LAYERS + layer, steps * LAYERS))
            change, at = {}, 0
            for name, n in zip(("video", "audio"), sizes):
                change[name] = torch.cat([F.linear(p * torch.rsqrt(p.square().mean(-1, keepdim=True) + 1e-6), adapters[f"final_linear_{name}.weight"])
                                          for p in (q.float() for q in s[at:at + n].split(CHUNK))])
                at += n
            video -= change["video"].T.view_as(video) * (times["video"][step] - times["video"][step + 1])
            audio -= change["audio"] * (times["audio"][step] - times["audio"][step + 1])
        if first_frame is not None:
            video[:, :1] = first_frame
        return video.cpu(), audio.cpu() * self.stats["std"] + self.stats["mean"]

    def run(self, shelf, s, sizes, rope, progress):
        """All layers on the residual streams s, in place. Weights are copied while the card computes with the ones before."""
        now = lambda: card.current_stream().record_event()

        def fetch(i, half, after):
            """after: when the layer before is done with the slot."""
            if self.layers[i].bank:
                self.layers[i].fetch(half, shelf.get(i)[0], self.copies, self.slots[half], after)
            else:
                bring(i, half)

        def bring(i, part, memory=None):
            """Of a dense layer. What is queued may still use the memory."""
            self.layers[i].fetch(part, shelf.get(i)[0], self.copies, self.layers[i].slot(part, memory), now())

        before = now()
        fetch(0, "attention", before)
        for i, layer in enumerate(self.layers):
            end = now()
            fetch(i, "mlp", end)
            if layer.bank:
                layer.bank.start(shelf.get(i)[1])
            layer.attend(s, sizes, rope, self.room, partial(bring, i))
            free = now()
            layer.feed(s, sizes, self.room, partial(bring, i))
            shelf.used(i, self.copies.record_event())
            before.synchronize()  # the card is at most a layer behind
            before = end
            progress(i + 1)
            if i + 1 < LAYERS:
                fetch(i + 1, "attention", free)
