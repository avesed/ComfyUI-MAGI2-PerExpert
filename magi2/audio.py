"""The decoder of EAR-VAE (github.com/Eps-Acoustic-Revolution-Lab/EAR_VAE, Apache-2.0): 64 channels at 43 Hz -> 44.1 kHz stereo."""
import torch
import torch.nn.functional as F
from comfy.ldm.audio.autoencoder import OobleckDecoder
from torch import nn

RATE = 44100


class Norm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return F.layer_norm(x, x.shape[-1:], self.gamma)


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.to_qkv, self.to_out = nn.Linear(dim, dim * 3, bias=False), nn.Linear(dim, dim, bias=False)

    def forward(self, x, angle):
        q, k, v = self.to_qkv(x).unflatten(-1, (3, self.heads, -1)).permute(2, 0, 3, 1, 4)
        turn = lambda t: t * angle.cos() + torch.cat([-t.chunk(2, -1)[1], t.chunk(2, -1)[0]], -1) * angle.sin()
        return self.to_out(F.scaled_dot_product_attention(turn(q), turn(k), v).transpose(1, 2).flatten(2))


class GLU(nn.Module):
    def __init__(self, dim, out):
        super().__init__()
        self.proj = nn.Linear(dim, out * 2)

    def forward(self, x):
        a, gate = self.proj(x).chunk(2, -1)
        return a * F.silu(gate)


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.pre_norm, self.self_attn, self.ff_norm, self.ff = Norm(dim), Attention(dim, heads), Norm(dim), nn.Module()
        self.ff.ff = nn.Sequential(GLU(dim, dim * 4), nn.Identity(), nn.Linear(dim * 4, dim))

    def forward(self, x, angle):
        x = x + self.self_attn(self.pre_norm(x), angle)
        return x + self.ff.ff(self.ff_norm(x))


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformers = nn.Module()
        self.transformers.layers = nn.ModuleList(Block(64, 2) for _ in range(2))
        self.decoder = OobleckDecoder(2, 128, 64, c_mults=[1, 2, 4, 8, 16], strides=[2, 4, 4, 4, 8], use_snake=True, final_tanh=False)

    def forward(self, x):
        """[1, frames, 64] -> [1, 2, samples]"""
        frequency = 1 / 10000 ** (torch.arange(0, 32, 2, device=x.device) / 32)
        angle = (torch.arange(x.shape[1], device=x.device)[:, None] * frequency).repeat(1, 2)
        for block in self.transformers.layers:
            x = block(x, angle)
        return self.decoder(x.transpose(1, 2))


def load(path):
    weights = torch.load(path, map_location="cpu", weights_only=True)
    decoder = Decoder()
    decoder.load_state_dict({k: v for k, v in weights.items() if k.startswith("decoder.") or k.startswith("transformers.layers.") and "beta" not in k})
    return decoder.eval()
