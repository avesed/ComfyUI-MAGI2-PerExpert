"""Attention with the card's kernels against PyTorch in fp32. Usage, from the repository: python -m tests.test_attention"""
import math

import torch

from magi2.card import DEVICE, kernels
from magi2.layer import BF, HEAD, KV_HEADS, Q_HEADS


def rotate(x, rope):
    a, b, rest = x.split([48, 48, 32], -1)
    sin, cos = rope[:, None].chunk(2, -1)
    return torch.cat([a * cos - b * sin, b * cos + a * sin, rest], -1)


def reference(q, k, v, rope, sinks, gate):
    q, k = (rotate(t * torch.rsqrt(t.square().mean(-1, keepdim=True)), rope).transpose(0, 1) for t in (q, k))
    k, v = (t.repeat_interleave(Q_HEADS // KV_HEADS, 0) for t in (k, v.transpose(0, 1)))
    logits = torch.cat([q @ k.transpose(1, 2) / math.sqrt(HEAD), sinks.view(-1, 1, 1).expand(-1, q.shape[1], 1)], -1)
    return ((logits.softmax(-1)[..., :-1] @ v).transpose(0, 1) * gate[..., None]).flatten(1)


@torch.inference_mode()
def test_attention(tokens=1000):
    torch.manual_seed(0)
    draw = lambda *shape: torch.randn(shape, device=DEVICE)
    v, angle = draw(tokens, KV_HEADS, HEAD), draw(tokens, 48)
    k = draw(tokens, KV_HEADS, HEAD) + 0.5
    q = k.repeat_interleave(Q_HEADS // KV_HEADS, 1) * 0.3 + draw(tokens, Q_HEADS, HEAD)
    rope, sinks, gate = torch.cat([angle.sin(), angle.cos()], 1), draw(Q_HEADS), torch.rand(tokens, Q_HEADS, device=DEVICE)
    attention, ones = kernels().attention(torch.empty(tokens, Q_HEADS * HEAD, dtype=BF, device=DEVICE)), torch.ones(HEAD, device=DEVICE)
    for at in range(0, tokens, 300):  # in pieces, as the layers do
        part = slice(at, at + 300)
        attention.put(at, *(t[part].flatten(1).to(BF) for t in (k, v)), ones, rope[part])
    attention.ready()
    right = reference(q, k, v, rope, sinks, gate)
    ways = {"attention": attention.run}
    if hasattr(attention, "run_sparse"):  # with every block computed
        attention.ready_sparse()
        ways["sparse attention"] = lambda *args: attention.run_sparse(*args, tokens, 0)
    for name, run in ways.items():
        out = torch.cat([run(q[at:at + 300].flatten(1).to(BF), ones, rope[at:at + 300], sinks, gate[at:at + 300]) for at in range(0, tokens, 300)])
        error = ((out.float() - right).norm() / right.norm()).item()
        print(f"{name} differs by {error:.2%}")
        assert error < 0.03


if __name__ == "__main__":
    test_attention()
