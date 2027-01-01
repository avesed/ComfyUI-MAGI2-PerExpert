"""MAGI-2's kernels on NVIDIA cards: kernels.cu, compiled with the NVRTC that comes with PyTorch when the model is first used."""
import ctypes
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HEADS, HEAD, KV_HEADS, TILE = 64, 128, 8, 64  # attention; TILE: keys at once, as in kernels.cu
MAX_SHARED = 8  # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
ROUND = 256     # as in kernels.cu
# name: (blocks from the arguments, threads per block, bytes of shared memory)
GRID = {
    "score": (lambda *a: 16 * -(-a[-1] // 8) // 8 + 1, 256, 0),
    "count": (lambda *a: a[-1] * 128 // 256 + 1, 256, 0),
    "plan": (lambda *a: 16, 256, 0),
    "place": (lambda *a: a[-1] * 128 // 256 + 1, 256, 0),
    "rotate": (lambda *a: a[-1], 512, 0),
    "gather": (lambda *a: a[-1] // 8 + 1, 256, 0),
    "gemm13": (lambda *a: 256 * 64, 128, 64 * 512),
    "rotate2": (lambda *a: a[-1] // 8 + 1, 256, 0),
    "gemm2": (lambda bank, plan, *a: (len(plan) - 256) * 8, 256, 64 * 512),
    "collect": (lambda *a: a[-1] // 8 + 1, 256, 0),
    "mix_in": (lambda *a: a[-1] // 32 + 1, 256, 256 * 6 * 16),
    "mix_out": (lambda *a: a[-1] // 8 + 1, 256, 0),
    "rms_norm": (lambda *a: a[-1] // 8 + 1, 256, 0),
    "swiglu": (lambda x, out, n, width: n * width // 512 + 1, 256, 0),
    "queries": (lambda q, *a: len(q) * 8, 256, 0),
    "attend": (lambda *a: 64 * -(-a[-1] // 128), 256, 2 * 2 * TILE * HEAD + 128 * TILE),
}


def compiled(source, arch):
    """The machine code for source on sm_<arch>."""
    major = torch.version.cuda.split(".")[0]
    rtc = ctypes.CDLL(f"nvrtc64_{major}0_0.dll" if sys.platform == "win32" else f"libnvrtc.so.{major}")
    program, size = ctypes.c_void_p(), ctypes.c_size_t()
    options = [f"--gpu-architecture=sm_{arch}".encode(), b"--std=c++17", b"--use_fast_math"]
    rtc.nvrtcCreateProgram(ctypes.byref(program), source, b"kernels.cu", 0, None, None)
    if rtc.nvrtcCompileProgram(program, len(options), (ctypes.c_char_p * len(options))(*options)):
        rtc.nvrtcGetProgramLogSize(program, ctypes.byref(size))
        log = ctypes.create_string_buffer(size.value)
        rtc.nvrtcGetProgramLog(program, log)
        raise RuntimeError(f"kernels.cu does not compile for sm_{arch}:\n{log.value.decode()}")
    rtc.nvrtcGetCUBINSize(program, ctypes.byref(size))
    code = ctypes.create_string_buffer(size.value)
    rtc.nvrtcGetCUBIN(program, code)
    rtc.nvrtcDestroyProgram(ctypes.byref(program))
    return code


class Kernels:
    TOGETHER = 1  # pieces that attention takes at once
    stream = torch.cuda.Stream  # for copies

    def __init__(self):
        device = torch.cuda.get_device_properties(torch.cuda.current_device())
        if device.major < 8:
            raise RuntimeError("MAGI-2 needs an RTX 30 series card or newer")
        torch.cuda.synchronize()  # makes torch's context the current one
        self.driver = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
        self.context = ctypes.c_void_p()
        self.driver.cuCtxGetCurrent(ctypes.byref(self.context))
        self.code = compiled((Path(__file__).parent / "kernels.cu").read_bytes(), f"{device.major}{device.minor}")
        module = ctypes.c_void_p()
        self.check(self.driver.cuModuleLoadData(ctypes.byref(module), self.code))
        self.functions = {}
        for name, (*_, shared) in GRID.items():
            self.functions[name] = ctypes.c_void_p()
            self.check(self.driver.cuModuleGetFunction(ctypes.byref(self.functions[name]), module, name.encode()))
            self.check(self.driver.cuFuncSetAttribute(self.functions[name], MAX_SHARED, shared))

    def check(self, error):
        if error:
            text = ctypes.c_char_p()
            self.driver.cuGetErrorString(error, ctypes.byref(text))
            raise RuntimeError(f"CUDA: {text.value.decode()}")

    @staticmethod
    def bring(x):
        """x, from page-locked RAM, on the card."""
        return x.to("cuda", non_blocking=True)

    def lock(self, size):
        """The address of page-locked RAM."""
        at = ctypes.c_void_p()
        self.driver.cuCtxSetCurrent(self.context)  # every thread has its own current context
        if self.driver.cuMemHostAlloc(ctypes.byref(at), ctypes.c_size_t(size), 0):
            raise MemoryError(f"{size / 1e9:.1f} GB of RAM could not be page-locked; give the loader a smaller ram_gb")
        return at.value

    def unlock(self, at):
        self.driver.cuCtxSetCurrent(self.context)
        self.driver.cuMemFreeHost(ctypes.c_void_p(at))

    def __call__(self, name, *args):
        """Tensors go as addresses, integers as C ints, on torch's current stream."""
        blocks, threads, shared = GRID[name]
        blocks = blocks(*args)
        values = [ctypes.c_void_p(a.data_ptr()) if torch.is_tensor(a) else ctypes.c_int(a) for a in args]
        pointers = (ctypes.c_void_p * len(values))(*map(ctypes.addressof, values))
        self.check(self.driver.cuLaunchKernel(self.functions[name], blocks, 1, 1, threads, 1, 1, shared,
                                              ctypes.c_void_p(torch.cuda.current_stream().cuda_stream), pointers, None))

    @staticmethod
    def shapes(tokens):
        """The parts that count and place want their counts in, the length of a head's plan."""
        return 1, 2 * 256 + tokens * 8 // ROUND

    @staticmethod
    def rounded(x):
        """Where the INT8 form of x [tokens, heads, D] bf16 goes: the second half of x's own rows. Results that replace x one
        head after the other never reach a head that is still needed."""
        return x.view(torch.int8).view(len(x), -1, x.shape[2])[:, x.shape[1]:]

    def norm(self, x, w):
        out = torch.empty_like(x)
        self("rms_norm", x, w, out, len(x))
        return out

    def swiglu7(self, x):
        out = x.new_empty(len(x), x.shape[1] // 2)
        self("swiglu", x, out, len(x), out.shape[1])
        return out

    def attention(self, room):
        return Attention(self, room)


def swap(x):
    """INT8 [..., rows, columns] in the order in which a warp loads them: every 8 rows and 64 columns are its 32 threads' uint4s."""
    x = x.unflatten(-1, (-1, 4, 4, 4)).unflatten(-5, (-1, 8))  # [..., rows / 8, 8, columns / 64, tile, thread, 4]
    return x.transpose(-5, -4).transpose(-3, -2).contiguous()


class Attention:
    """put() the tokens' k and v in pieces, then ready(), then run() for the q of the tokens in pieces."""

    def __init__(self, run, room):
        """room: [tokens, HEADS * HEAD] bf16 to keep k and v in."""
        self.run_kernel, self.tokens = run, len(room)
        k, v = room.flatten()[:2 * KV_HEADS * self.tokens * HEAD].view(2, KV_HEADS, self.tokens, HEAD)
        self.k, self.v = k.view(torch.float16), v

    def put(self, at, k, v, k_norm, rope):
        """k, v: [n, KV_HEADS * HEAD] bf16 of the tokens from `at` on; rope [n, 96] = sin, cos."""
        n = len(k)
        k = k.reshape(n, KV_HEADS, HEAD).float()
        k = k * torch.rsqrt(k.square().mean(-1, keepdim=True) + 1e-6) * k_norm
        sin, cos = rope[:, None].chunk(2, -1)
        a, b, rest = k.split([48, 48, 32], -1)
        self.k[:, at:at + n] = torch.cat([a * cos - b * sin, b * cos + a * sin, rest], -1).transpose(0, 1)
        self.v[:, at:at + n] = v.reshape(n, KV_HEADS, HEAD).transpose(0, 1)

    def ready(self):
        """After the last put(). The INT8 keys and values go where the bf16 ones were."""
        tiles = lambda t: F.pad(t, (0, 0, 0, -self.tokens % TILE)).view(-1, TILE, HEAD)
        self.mean = self.k.mean(1, keepdim=True, dtype=torch.float32)
        self.v_scale = self.v.abs().amax(1).float().clamp_(min=1e-8) / 127
        k8, v8 = (t.view(torch.int8).flatten().split(-(-self.tokens // TILE) * TILE * HEAD) for t in (self.k, self.v))
        scales = []
        for h in range(KV_HEADS):
            k, v = tiles(self.k[h] - self.mean[h]), tiles(self.v[h] / self.v_scale[h])
            scales.append(k.abs().amax((1, 2)).clamp_(min=1e-8) / 127)
            k8[h].copy_(swap(k.div_(scales[h][:, None, None]).round_().char()).flatten())
            v8[h].copy_(swap(v.round_().char().transpose(1, 2)).flatten())
        self.k_scale = torch.stack(scales)

    def run(self, q, q_norm, rope, sinks, gate):
        """[n, HEADS * HEAD] bf16 for q [n, HEADS * HEAD] bf16, times gate [n, HEADS]. sinks [HEADS]: the logit each head can
        attend to instead."""
        q8, q_scale, out = q.new_empty(HEADS, len(q), HEAD, dtype=torch.int8), gate.new_empty(HEADS, len(q)), torch.empty_like(q)
        self.run_kernel("queries", q, q_norm, rope, q8, q_scale, len(q))
        self.run_kernel("attend", q8, q_scale, self.k, self.k_scale, self.mean, self.v, self.v_scale, sinks, gate, out, self.tokens, len(q))
        return out
