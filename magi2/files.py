"""The model's files in page-locked RAM: as many layers as fit stay, the others are read again ahead of every use."""
import ctypes
import itertools
import json
import os
import weakref
from concurrent.futures import ThreadPoolExecutor

import torch

from .card import kernels

READERS = 8  # threads that read a file, each its share in one go: while the card's libraries hold the GIL none could start another
SPARE = 2    # buffers that the layers which do not stay take turns in


def locked(size):
    """Page-locked RAM. PyTorch would round the size up to a power of two and keep the RAM for itself afterwards."""
    at = kernels().lock(size)
    memory = (ctypes.c_uint8 * size).from_address(at)
    weakref.finalize(memory, kernels().unlock, at)
    return torch.frombuffer(memory, dtype=torch.uint8)


def read(path, buffer):
    size = os.path.getsize(path)
    share = -(-size // READERS)

    def part(at):
        view = memoryview(buffer.numpy())[at:min(at + share, size)]
        with open(path, "rb", buffering=0) as f:
            f.seek(at)
            while n := f.readinto(view):
                view = view[n:]
            if hasattr(os, "posix_fadvise"):  # not a second copy in the page cache
                os.posix_fadvise(f.fileno(), at, share, os.POSIX_FADV_DONTNEED)

    with ThreadPoolExecutor(READERS) as pool:
        list(pool.map(part, range(0, size, share)))
    return buffer


def offsets(path):
    """Where each tensor's data starts in a safetensors file."""
    with open(path, "rb") as f:
        start = 8 + int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(start - 8))
    return {k: start + t["data_offsets"][0] for k, t in header.items() if k != "__metadata__"}


class Shelf:
    def __init__(self, layers, ram):
        """layers: the files of each layer. ram: bytes for all of them."""
        self.layers, self.disk = layers, ThreadPoolExecutor(1)
        sizes = [[os.path.getsize(p) for p in files] for files in layers]
        routed = [i for i, files in enumerate(layers) if len(files) > 1]
        buffer = [max(n) for n in zip(*(sizes[i] for i in routed))]
        ram -= sum(sum(sizes[i]) for i in range(len(layers)) if i not in routed)
        stay = int((ram - SPARE * sum(buffer)) / sum(buffer))
        if stay < 0:
            raise MemoryError(f"MAGI-2 needs {(SPARE * sum(buffer) - ram) / 1e9:.0f} GB more free RAM")
        stay = stay + SPARE if stay + SPARE >= len(routed) else stay
        self.staying = min(stay, len(routed)), len(routed)
        self.moving = [r for i, r in enumerate(routed) if (i + 1) * stay // len(routed) == i * stay // len(routed)]  # spread evenly
        self.order, self.files = itertools.cycle(self.moving), {}
        first = self.moving[:SPARE]
        for i in sorted({*range(len(layers))} - {*self.moving[SPARE:]}):
            self.files[i] = self.disk.submit(self.fill, i, None, buffer if i in first else sizes[i])
        for _ in first:
            next(self.order)

    def fill(self, i, copied, target):
        """target: buffers, or the sizes of new ones; they are free once `copied` has happened on the card."""
        if copied:
            copied.synchronize()
        return [read(p, locked(b) if isinstance(b, int) else b) for p, b in zip(self.layers[i], target)]

    def get(self, i):
        """The bytes of layer i's files."""
        return self.files[i].result()

    def used(self, i, copied):
        """Layer i is on the card once `copied` has happened there."""
        if i in self.moving:
            following = next(self.order)
            self.files[following] = self.disk.submit(self.fill, following, copied, self.files.pop(i).result())

    def close(self):
        self.disk.shutdown(cancel_futures=True)
        self.files.clear()
