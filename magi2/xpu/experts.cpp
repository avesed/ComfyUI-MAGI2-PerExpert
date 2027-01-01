// MAGI-2's experts on Xe2 (Arc B580) in explicit SIMD, straight from the FITQ 2.0 streams of expert_bits.py.
// A work-group decodes a slice of one expert to INT8 in shared local memory and multiplies all its tokens by it (XMX).
// Order per layer: score, count, plan, place, rotate, then per head: gather, gemm13, rotate2, gemm2, collect. Built by build.sh.
#include "common.hpp"

constexpr auto S8 = xmx::dpas_argument_type::s8;
constexpr int D = 512, FF = 2048, HEADS = 16, EXPERTS = 256, TOPK = 8;
constexpr int STREAMS = 4, C = 6144;  // the residual streams of a token
constexpr int M = 32;        // token rows per tile
constexpr int CHUNK = 512;   // tokens that one thread counts and places

struct Matrix {       // one expert's w13 or w2
  const u32* words;   // [N / 16, K / 16, words per tile]
  const float* scale; // [N]
  int code;
  float step;         // weight of one INT8 step
};
struct Share {        // the rows of one expert among a head's rows
  int expert, first, rows;
};

// ---- FITQ 2.0 ----

enum Mode { Q2, Q3, U4 };
struct Spec {
  int V, stride, state, fine, words, coarse, delta;
  Mode mode;
  int twice;    // INT8 weight = q * (1 + twice) - centre
  u32 bias;     // 0x80 - centre in every byte
};
constexpr Spec SPEC[] = {
    {8, 8, 32, 0, 8, 8, 0, U4, 1, 0x71717171},      // fq1
    {4, 7, 32, 0, 14, 14, 0, Q2, 0, 0x71717171},    // fq1p75
    {4, 8, 32, 0, 16, 16, 0, Q3, 1, 0x53535353},    // fq2
    {4, 10, 32, 0, 20, 20, 0, Q3, 1, 0x53535353},   // fq2p5
    {4, 8, 32, 1, 24, 16, 3, Q2, 0, 0x6D6D6D6D},    // fq3
    {4, 6, 24, 2, 28, 12, 2, Q2, 0, 0x6B6B6B6B},    // fq3p5
    {4, 8, 32, 2, 32, 16, 2, Q3, 1, 0x47474747},    // fq4
    {4, 10, 32, 2, 36, 20, 2, Q3, 1, 0x47474747},   // fq4p5
};
constexpr u32 K0[] = {0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423};
constexpr u32 K1[] = {0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37};
using Lanes = std::array<int, 16>;

// out[i] = w[idx(i)], as few register moves as the pattern allows
template <Lanes IDX, int I = 0, int N>
ESIMD_INLINE void permute(simd<u32, 16>& out, simd<u32, N>& w) {
  if constexpr (I < 16) {
    constexpr auto runs = [] {
      int up = 1, pairs = 1;
      while (I + up < 16 && IDX[I + up] == IDX[I] + up) ++up;
      while (I + pairs < 16 && IDX[I + pairs] == IDX[I] + pairs / 2) ++pairs;
      return std::array<int, 2>{up, pairs & ~1};
    }();
    constexpr int from = IDX[I];
    if constexpr (runs[1] > runs[0]) {
      out.template select<runs[1], 1>(I) = w.template replicate_vs_w_hs<runs[1] / 2, 1, 2, 0>(from);
      permute<IDX, I + runs[1]>(out, w);
    } else {
      out.template select<runs[0], 1>(I) = w.template select<runs[0], 1>(from);
      permute<IDX, I + runs[0]>(out, w);
    }
  }
}

template <class F>
constexpr Lanes lanes(F f) {
  Lanes a{};
  for (int i = 0; i < 16; ++i) a[i] = f(i);
  return a;
}
constexpr bool same(Lanes a) {
  for (int v : a)
    if (v != a[0]) return false;
  return true;
}
template <Lanes A>
ESIMD_INLINE simd<u32, 16> constant() {
  constexpr u32 first = A[0];
  simd<u32, 16> v = first;
  if constexpr (!same(A)) each<16>([&](auto i) {
    constexpr u32 lane = A[i];
    v[i] = lane;
  });
  return v;
}

// a | b, hidden from LLVM: it would make a funnel shift of it, which the SPIR-V translator turns into a second entry point
ESIMD_INLINE simd<u32, 16> join(simd<u32, 16> a, simd<u32, 16> b) {
  return bfn<bfn_t::x | bfn_t::y>(a, b, b);
}

// The four values at columns 4 q .. 4 q + 3 of all 16 rows of a tile, as the INT8 bytes XMX wants them
template <int C, int Q, int R>
ESIMD_INLINE simd<u32, 16> decode_row(simd<u32, R>& ring, simd<u32, SPEC[C].words>& w) {
  constexpr Spec S = SPEC[C];
  constexpr int per = S.V / 4, sub = Q % per;
  constexpr Lanes step = lanes([=](int n) { return (4 * n + Q) / per; });
  constexpr Lanes bit = lanes([=](int n) { return (step[n] + 1) * S.stride - S.state + 32; });
  constexpr Lanes idx = lanes([=](int n) { return bit[n] >> 5; });
  constexpr Lanes next = lanes([=](int n) { return (bit[n] >> 5) + 1; });
  constexpr Lanes left = lanes([=](int n) { return bit[n] & 31; });
  constexpr Lanes right = lanes([=](int n) { return 31 - (bit[n] & 31); });
  simd<u32, 16> state;
  permute<idx>(state, ring);
  constexpr int shift = left[0];
  if constexpr (!(same(left) && shift == 0)) {
    simd<u32, 16> low;
    permute<next>(low, ring);
    if constexpr (same(left))
      state = join(state << shift, low >> (32 - shift));
    else
      state = join(state << constant<left>(), (low >> 1) >> constant<right>());
  }
  if constexpr (S.state < 32) state >>= 32 - S.state;

  constexpr Lanes k0 = lanes([=](int n) { return int(K0[step[n] & 3]); });
  constexpr Lanes k1 = lanes([=](int n) { return int(K1[step[n] & 3]); });
  constexpr u32 LOW = 0x0F0F0F0F;
  simd<u32, 16> a = state * constant<k0>(), v;
  if constexpr (S.mode == U4) {
    if constexpr (sub == 0) v = a & LOW; else v = (a >> 4) & LOW;
  } else {
    v = (a & LOW) + ((a >> 4) & LOW);
    if constexpr (S.mode == Q3) v += simd<u32, 16>(state * constant<k1>()) & LOW;
  }
  if constexpr (S.fine == 1) {
    constexpr Lanes word = lanes([=](int n) { return S.coarse + step[n] / 8; });
    constexpr Lanes at = lanes([=](int n) { return step[n] % 8; });
    simd<u32, 16> f;
    permute<word>(f, w);
    v += ((f >> constant<at>()) & 0x01010101) << S.delta;
  } else if constexpr (S.fine == 2) {
    simd<u32, 16> f = w.template select<16, 1>(S.coarse);
    v += ((f >> (2 * Q)) & 0x03030303) << S.delta;
  }
  if constexpr (S.twice) v <<= 1;
  return (v + S.bias) ^ 0x80808080;
}

template <int N>
ESIMD_INLINE simd<u32, N> load_words(const u32* p) {
  simd<u32, N> v;
  constexpr int full = N / 64;
  each<full>([&](auto i) { v.template select<64, 1>(64 * i) = block_load<u32, 64>(p + 64 * i, properties{alignment<4>}); });
  if constexpr (N % 64) v.template select<N % 64, 1>(64 * full) = block_load<u32, N % 64>(p + 64 * full, properties{alignment<4>});
  return v;
}

// 16 tiles side by side into shared local memory, 256 bytes each: 4 rows of 16 dwords
template <int C>
ESIMD_INLINE void decode_tiles(const u32* p, u32 slm) {
  constexpr Spec S = SPEC[C];
  simd<u32, 16 * S.words> all = load_words<16 * S.words>(p);
  each<16>([&](auto t) {
    simd<u32, S.words> w = all.template select<S.words, 1>(t * S.words);
    simd<u32, S.coarse + 1> ring;  // the stream is a ring: its last word also comes first
    ring[0] = w[S.coarse - 1];
    ring.template select<S.coarse, 1>(1) = w.template select<S.coarse, 1>(0);
    simd<u32, 64> out;
    out.template select<16, 1>(0) = decode_row<C, 0>(ring, w);
    out.template select<16, 1>(16) = decode_row<C, 1>(ring, w);
    out.template select<16, 1>(32) = decode_row<C, 2>(ring, w);
    out.template select<16, 1>(48) = decode_row<C, 3>(ring, w);
    slm_block_store<u32, 64>(slm + 256 * t, out);
  });
}

ESIMD_INLINE void decode_any(int code, const u32* p, int tile, u32 slm) {
  each<8>([&](auto c) {
    constexpr int words = SPEC[c].words;
    if (code == c) decode_tiles<c>(p + tile * words, slm);
  });
}

// ---- Rotation and INT8 rounding of the activations ----

// Fast Walsh-Hadamard transform of the N values from x[AT] on in natural order, not normalized
template <int AT, int N, int ALL>
ESIMD_INLINE void hadamard(simd<float, 32> (&x)[ALL]) {
  each<N / 32>([&](auto i) {
    each<5>([&](auto) {
      simd<float, 16> a = x[AT + i].template select<16, 2>(0), b = x[AT + i].template select<16, 2>(1);
      x[AT + i].template select<16, 1>(0) = a + b;
      x[AT + i].template select<16, 1>(16) = a - b;
    });
  });
  each<5>([&](auto s) {
    constexpr int h = 1 << s;
    if constexpr (32 * h < N)
      each<N / 64>([&](auto n) {
        constexpr int j = AT + n / h * 2 * h + n % h;
        simd<float, 32> a = x[j], b = x[j + h];
        x[j] = a + b;
        x[j + h] = a - b;
      });
  });
}

// One row of bf16 -> sign flips, Hadamard blocks of ROT, INT8 with one scale per row
template <int N, int ROT>
ESIMD_INLINE void rotate_row(const bf16* in, const u32* signs, int8_t* out, float* scale, float weight = 1) {
  simd<float, 32> x[N / 32], top = 0;
  simd<u32, N / 32> flip = block_load<u32, N / 32>(signs, properties{alignment<4>});
  simd<u32, 32> up(31, -1);
  each<N / 32, 4>([&](auto i) {
    simd<u32, 64> four = block_load<u32, 64>(reinterpret_cast<const u32*>(in + 32 * i), properties{alignment<64>});
    each<4>([&](auto j) {
      simd<u32, 32> v = four.template bit_cast_view<uint16_t>().template select<32, 1>(32 * j);
      u32 f = flip[i + j];
      v = (v << 16) ^ ((simd<u32, 32>(f) << up) & 0x80000000);
      x[i + j] = v.template bit_cast_view<float>();
    });
  });
  each<N / ROT>([&](auto i) { hadamard<i * ROT / 32, ROT>(x); });
  each<N / 32>([&](auto i) { top = max(top, abs(x[i])); });
  const float norm = ROT == 1024 ? 0.03125f : 0.04419417382415922f;
  float peak = std::max(hmax<float>(top) * norm, 1e-8f);
  float mul = norm * (127.0f / peak);
  each<N / 32, 8>([&](auto i) {
    simd<int8_t, 256> q;
    each<8>([&](auto j) { q.template select<32, 1>(32 * j) = simd<int, 32>(rnde<float, 32>(simd<float, 32>(x[i + j] * mul))); });
    block_store<u32, 64>(reinterpret_cast<u32*>(out + 32 * i), q.template bit_cast_view<u32>().read(), properties{alignment<64>});
  });
  block_store<float, 1>(scale, simd<float, 1>(peak / 127.0f * weight));
}

// ---- Grouped INT8 matrix product ----

// a [rows, K] sorted by expert. GATED: gate and up halves of w13, SwiGLU7, bf16 [rows, FF]. Otherwise w2: bf16 [rows, D].
constexpr int THREADS(int K, int SLICE) { return SLICE * K / 4096; }  // a core has 32 threads and 128 KB of shared local memory
template <int K, int SLICE, int TILE, bool GATED>
ESIMD_INLINE void gemm(sycl::nd_item<1> it, const Matrix* bank, const Share* plan, int slices, const int8_t* a, const float* a_scale, void* out) {
  slm_init<SLICE * K>();
  const int group = it.get_group(0), me = it.get_local_id(0), slice = group % slices;
  const Share job = plan[group / slices];
  if (job.rows == 0) return;
  const Matrix w8 = bank[job.expert];

  constexpr int HALF = GATED ? SLICE / 2 : SLICE;
  constexpr int TILES = K / 256, ROWS16 = SLICE / 16;
  for (int t = me; t < ROWS16 * TILES; t += THREADS(K, SLICE)) {
    int r = t / TILES, c = t % TILES;
    int row = slice * (HALF / 16) + (r < HALF / 16 ? r : r - HALF / 16 + FF / 16);
    decode_any(w8.code, w8.words, row * (K / 16) + 16 * c, (r * TILES + c) * 4096);
  }
  barrier();

  constexpr int COLS = TILE / 16, WIDE = GATED ? TILE / 2 : TILE, PARTS = HALF / WIDE;
  const int blocks = (job.rows + M - 1) / M;
  for (int t = me; t < blocks * PARTS; t += THREADS(K, SLICE)) {
    const int first = job.first + t / PARTS * M, part = t % PARTS;
    const int rows = std::min(M, job.first + job.rows - first);
    simd<float, M> xs = block_load<float, M>(a_scale + first, properties{alignment<4>});
    auto column = [=](int b) -> u32 {  // tile column b of this part in shared local memory
      if (!GATED) return part * COLS + b;
      return part * (COLS / 2) + (b < COLS / 2 ? b : HALF / 16 + b - COLS / 2);
    };
    simd<int, 128> acc[COLS][4];  // 8 rows of 16 columns each
    each<COLS>([&](auto b) { each<4>([&](auto m) { acc[b][m] = 0; }); });
    auto load = [=](int k) {  // two blocks of 32 columns, each [M, 8 dwords]
      return load_2d<u32, 8, M, 2>(reinterpret_cast<const u32*>(a), K - 1, first + rows - 1, K - 1, k / 4, first);
    };
    simd<u32, 16 * M> x = load(0);
    for (int k = 0; k < K; k += 64) {
      simd<u32, 16 * M> next = load(std::min(k + 64, K - 64));  // on its way while x is multiplied
      each<2>([&](auto c) {
        simd<uint64_t, 64> w[COLS];
        each<COLS>([&](auto b) { w[b] = slm_block_load<uint64_t, 64>(column(b) * K * 16 + (k + 32 * c) * 16); });
        each<COLS>([&](auto b) {
          each<4>([&](auto m) {
            simd<u32, 64> y = x.template select<64, 1>(8 * M * c + 64 * m);
            acc[b][m] = xmx::dpas<8, 8, int, int, uint64_t, u32, S8, S8>(acc[b][m], w[b], y);
          });
        });
      });
      x = next;
    }

    const int at = slice * HALF + part * WIDE;
    simd<float, WIDE> sg = block_load<float, WIDE>(w8.scale + at, properties{alignment<4>}), su;
    if constexpr (GATED) su = block_load<float, WIDE>(w8.scale + FF + at, properties{alignment<4>});
    sg *= w8.step;
    if constexpr (GATED) su *= w8.step;
    each<4>([&](auto m) {
      simd<bf16, 8 * WIDE> y;
      each<8>([&](auto r) {
        const float s = xs[8 * m + r];
        simd<float, WIDE> v, u;
        each<WIDE / 16>([&](auto b) { v.template select<16, 1>(16 * b) = simd<int, 16>(acc[b][m].template select<16, 1>(16 * r)); });
        v *= sg * s;
        if constexpr (GATED) {
          each<WIDE / 16>([&](auto b) { u.template select<16, 1>(16 * b) = simd<int, 16>(acc[COLS / 2 + b][m].template select<16, 1>(16 * r)); });
          v = min(v, 7.0f);
          u = max(min(simd<float, WIDE>(u * su * s), 7.0f), -7.0f) + 1.0f;
          simd<float, WIDE> e = exp(simd<float, WIDE>(v * -1.702f)) + 1.0f;
          v = v * u * inv(e);
        }
        y.template select<WIDE, 1>(WIDE * r) = simd<bf16, WIDE>(v);
      });
      constexpr int PITCH = 2 * (GATED ? FF : D);
      store_2d<u32, WIDE / 2, 8>(static_cast<u32*>(out), PITCH - 1, first + rows - 1, PITCH - 1, at / 2, first + 8 * m,
                                 y.template bit_cast_view<u32>().read());
    });
  }
}

// ---- Routing: the TOPK experts of every token, and every head's rows sorted by expert ----

// 8 tokens of one head: sigmoid(x @ router), the best TOPK by score + bias, their scores normalized to a sum of 5.16
ESIMD_INLINE void score_rows(const bf16* x, const float* router, const float* bias, int rows, int* ids, float* prob) {
  constexpr int PIECE = 64, PIECES = EXPERTS / PIECE;
  simd<float, PIECE> sum[8][PIECES];
  each<8>([&](auto r) { each<PIECES>([&](auto i) { sum[r][i] = 0; }); });
  for (int c = 0; c < D; c += 32) {
    simd<u32, 256> v = load_2d<uint16_t, 32, 8>(reinterpret_cast<const uint16_t*>(x), 2 * D - 1, rows - 1, 2 * HEADS * D - 1, c, 0);
    v <<= 16;
    simd<float, 256> f = v.bit_cast_view<float>().read();
    for (int j = 0; j < 32; j += 2) {  // a loop, or the compiler moves all router loads to the front
      simd<float, 16> two;
      each<8>([&](auto r) { two.template select<2, 1>(2 * r) = f.template select<2, 1>(32 * r + j); });
      each<2>([&](auto n) {
        each<PIECES>([&](auto i) {
          simd<float, PIECE> w = block_load<float, PIECE>(router + (c + j + n) * EXPERTS + i * PIECE, properties{alignment<64>});
          each<8>([&](auto r) { sum[r][i] += w * two.template replicate_w<PIECE, 1>(2 * r + n); });
        });
      });
    }
  }
  each<8>([&](auto r) {
    if (r >= rows) return;
    simd<float, EXPERTS> v = block_load<float, EXPERTS>(bias, properties{alignment<4>});
    each<PIECES>([&](auto i) {
      sum[r][i] = inv(simd<float, PIECE>(exp(simd<float, PIECE>(-sum[r][i])) + 1.0f));
      v.template select<PIECE, 1>(i * PIECE) += sum[r][i];
    });
    simd<uint16_t, TOPK> id;
    each<TOPK>([&](auto k) {
      simd<uint16_t, EXPERTS> at(0, 1);
      at.merge(0xFFFF, v < hmax<float>(v));
      const uint16_t e = hmin<uint16_t>(at);
      id[k] = e;
      v[e] = -1e30f;
    });
    each<PIECES>([&](auto i) { v.template select<PIECE, 1>(i * PIECE) = sum[r][i]; });
    simd<float, TOPK> p = v.iselect(id);
    p *= 5.16f / std::max(reduce<float>(p, std::plus<>()), 1e-12f);
    block_store<int, TOPK>(ids + r * TOPK, simd<int, TOPK>(id), properties{alignment<4>});
    block_store<float, TOPK>(prob + r * TOPK, p, properties{alignment<4>});
  });
}

// ---- Residual mixes (manifold-constrained hyper-connections) ----

ESIMD_INLINE simd<float, 32> sigmoid(simd<float, 32> x) { return inv(simd<float, 32>(exp(simd<float, 32>(-x)) + 1.0f)); }

// A 4 x 4 matrix made doubly stochastic by 20 rounds of Sinkhorn-Knopp, from a softmax of each row
ESIMD_INLINE simd<float, 16> balance(simd<float, 16> logits) {
  simd<float, 4> top;
  each<4>([&](auto i) { top[i] = hmax<float>(simd<float, 4>(logits.template select<4, 1>(4 * i))); });
  simd<float, 16> m = exp(simd<float, 16>(logits - top.replicate_vs_w_hs<4, 1, 4, 0>(0)));
  auto rows = [&] {
    simd<float, 4> s = m.select<4, 4>(0) + m.select<4, 4>(1) + m.select<4, 4>(2) + m.select<4, 4>(3);
    s = inv(s);
    m *= s.replicate_vs_w_hs<4, 1, 4, 0>(0);
  };
  rows();
  m += 1e-12f;
  for (int i = 0; i < 20; ++i) {
    simd<float, 4> s = m.select<4, 1>(0) + m.select<4, 1>(4) + m.select<4, 1>(8) + m.select<4, 1>(12);
    s = inv(s);
    m *= s.replicate<4>();
    rows();
  }
  return m;
}

// ---- Entry points: queue = the address of torch's sycl::queue, pointers = device memory ----

extern "C" {
// Page-locked RAM
void* magi2_lock(sycl::queue* q, size_t size) { return sycl::malloc_host(size, *q); }
void magi2_unlock(sycl::queue* q, void* at) { sycl::free(at, *q); }

// Later copies on q wait for the event. A copy of a few bytes does that on the copy engine; a barrier would hold up the one that computes
void magi2_wait(sycl::queue* q, uint8_t* room, sycl::event* event) { q->memcpy(room, room + 64, 64, *event); }

// from: page-locked RAM. Done by the computing engine: the copy engine would first finish the large copies it has
void magi2_bring(sycl::queue* q, const float* from, float* to, int n) {
  q->parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { to[i] = from[i]; });
}

// x [tokens, HEADS, D] bf16, signs [HEADS, D / 32] -> a INT8 of the same shape, scale [tokens, HEADS]
void magi2_rotate(sycl::queue* q, const bf16* x, const u32* signs, int8_t* a, float* scale, int tokens) {
  launch(q, tokens, HEADS, [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
    const size_t i = it.get_global_id(0);
    rotate_row<D, D>(x + i * D, signs + i % HEADS * (D / 32), a + i * D, scale + i);
  });
}

// x [tokens, HEADS, D] bf16, router [HEADS, D, EXPERTS], bias [HEADS, EXPERTS] -> ids and prob [HEADS, tokens, TOPK]
void magi2_score(sycl::queue* q, const bf16* x, const float* router, const float* bias, int* ids, float* prob, int tokens) {
  const int blocks = (tokens + 7) / 8;
  launch(q, size_t(HEADS) * blocks, 1, [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
    const int h = it.get_global_id(0) / blocks, t = it.get_global_id(0) % blocks * 8;
    const size_t out = (size_t(h) * tokens + t) * TOPK;
    score_rows(x + (size_t(t) * HEADS + h) * D, router + h * D * EXPERTS, bias + h * EXPERTS, std::min(8, tokens - t), ids + out, prob + out);
  });
}

// ids -> counts [HEADS, chunks, EXPERTS]
void magi2_count(sycl::queue* q, const int* ids, int* counts, int tokens) {
  const int chunks = (tokens + CHUNK - 1) / CHUNK;
  q->parallel_for(sycl::range<1>(HEADS * chunks), [=](sycl::id<1> i) SYCL_ESIMD_KERNEL {
    const int h = i[0] / chunks, c = i[0] % chunks;
    simd<int, EXPERTS> n = 0;
    for (int t = c * CHUNK; t < std::min(tokens, (c + 1) * CHUNK); ++t) {
      simd<uint16_t, TOPK> e = block_load<int, TOPK>(ids + (size_t(h) * tokens + t) * TOPK, properties{alignment<4>});
      simd<int, TOPK> v = n.iselect(e);
      n.iupdate(e, v + 1, simd_mask<TOPK>(1));
    }
    block_store<int, EXPERTS>(counts + i[0] * EXPERTS, n, properties{alignment<4>});
  });
}

// counts -> plan [HEADS, EXPERTS], the largest share first; counts become the first row of each chunk and expert
void magi2_plan(sycl::queue* q, int* counts, Share* plan, int tokens) {
  const int chunks = (tokens + CHUNK - 1) / CHUNK;
  launch(q, HEADS, 1, [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
    const int h = it.get_global_id(0);
    int* mine = counts + h * chunks * EXPERTS;
    simd<int, EXPERTS> rows = 0, first;
    for (int c = 0; c < chunks; ++c) rows += block_load<int, EXPERTS>(mine + c * EXPERTS, properties{alignment<4>});
    for (int e = 0, sum = 0; e < EXPERTS; ++e) {
      first[e] = sum;
      sum += rows[e];
    }
    simd<int, EXPERTS> at = first, left = rows;
    for (int c = 0; c < chunks; ++c) {
      simd<int, EXPERTS> n = block_load<int, EXPERTS>(mine + c * EXPERTS, properties{alignment<4>});
      block_store<int, EXPERTS>(mine + c * EXPERTS, at, properties{alignment<4>});
      at += n;
    }
    const simd<uint16_t, EXPERTS> number(0, 1);
    for (int i = 0; i < EXPERTS; ++i) {
      simd<uint16_t, EXPERTS> best = 0xFFFF;
      best.merge(number, left == hmax<int>(left));
      const uint16_t e = hmin<uint16_t>(best);
      simd<int, 3> share;
      share[0] = e;
      share[1] = first[e];
      share[2] = rows[e];
      block_store<int, 3>(reinterpret_cast<int*>(plan + h * EXPERTS + i), share, properties{alignment<4>});
      left[e] = -1;
    }
  });
}

// ids, prob, starts (counts after magi2_plan) -> the token and weight of each row [HEADS, rows], and each token's rows (place, like ids)
void magi2_place(sycl::queue* q, const int* ids, const float* prob, const int* starts, int* order, float* weight, int* place, int tokens) {
  const int chunks = (tokens + CHUNK - 1) / CHUNK;
  q->parallel_for(sycl::range<1>(HEADS * chunks), [=](sycl::id<1> i) SYCL_ESIMD_KERNEL {
    const int h = i[0] / chunks, c = i[0] % chunks;
    const size_t base = size_t(h) * tokens * TOPK;
    simd<int, EXPERTS> next = block_load<int, EXPERTS>(starts + i[0] * EXPERTS, properties{alignment<4>});
    for (int t = c * CHUNK; t < std::min(tokens, (c + 1) * CHUNK); ++t) {
      simd<uint16_t, TOPK> e = block_load<int, TOPK>(ids + base + t * TOPK, properties{alignment<4>});
      simd<int, TOPK> row = next.iselect(e);
      next.iupdate(e, row + 1, simd_mask<TOPK>(1));
      simd<u32, TOPK> offset = row * 4;
      scatter<int, TOPK>(order + base, offset, simd<int, TOPK>(t));
      scatter<float, TOPK>(weight + base, offset, block_load<float, TOPK>(prob + base + t * TOPK, properties{alignment<4>}));
      block_store<int, TOPK>(place + base + t * TOPK, row, properties{alignment<4>});
    }
  });
}

// order [rows]: the token of each routed row, sorted by expert -> those rows of a and scale (head h's part of rotate's output)
void magi2_gather(sycl::queue* q, const int8_t* a, const float* scale, const int* order, int8_t* sorted, float* sorted_scale, int rows) {
  q->parallel_for(sycl::range<1>(rows), [=](sycl::id<1> i) SYCL_ESIMD_KERNEL {
    const int64_t t = order[i[0]];
    block_store<uint64_t, 64>(reinterpret_cast<uint64_t*>(sorted + i[0] * D),
                              block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(a + t * HEADS * D)));
    sorted_scale[i[0]] = scale[t * HEADS];
  });
}

// a [rows, D] INT8, scale [rows + 32] -> hidden [rows, FF] bf16
void magi2_gemm13(sycl::queue* q, const Matrix* bank, const Share* plan, const int8_t* a, const float* scale, bf16* hidden) {
  constexpr int SLICE = 64, SLICES = 2 * FF / SLICE;
  launch(q, size_t(EXPERTS) * SLICES, THREADS(D, SLICE), [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
    gemm<D, SLICE, 64, true>(it, bank, plan, SLICES, a, scale, hidden);
  });
}

// hidden, signs [FF / 32], prob [rows] -> a INT8 [rows, FF], scale [rows] times the routing weight
void magi2_rotate2(sycl::queue* q, const bf16* hidden, const u32* signs, const float* prob, int8_t* a, float* scale, int rows) {
  launch(q, rows, 1, [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
    const size_t i = it.get_global_id(0);
    rotate_row<FF, 1024>(hidden + i * FF, signs, a + i * FF, scale + i, prob[i]);
  });
}

// a [rows, FF] INT8, scale [rows + 32] -> y [rows, D] bf16
void magi2_gemm2(sycl::queue* q, const Matrix* bank, const Share* plan, const int8_t* a, const float* scale, bf16* y) {
  constexpr int SLICE = 32, SLICES = D / SLICE;
  launch(q, size_t(EXPERTS) * SLICES, THREADS(FF, SLICE), [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
    gemm<FF, SLICE, 32, false>(it, bank, plan, SLICES, a, scale, y);
  });
}

// x [tokens, C] bf16 over its root mean square, times w [C] -> out
void magi2_rms_norm(sycl::queue* q, const bf16* x, const float* w, bf16* out, int tokens) {
  constexpr int N = 512;  // columns at once
  launch(q, tokens, 1, [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
    const size_t at = it.get_global_id(0) * C;
    simd<float, N> power = 0;
    for (int c = 0; c < C; c += N) {
      simd<float, N> v = load_run<N>(x + at + c);
      power += v * v;
    }
    const float scale = rsqrt<float>(reduce<float>(power, std::plus<>()) / C + 1e-6f);
    for (int c = 0; c < C; c += N) store_run<N>(out + at + c, load_run<N>(x + at + c) * block_load<float, N>(w + c, properties{alignment<64>}) * scale);
  });
}

// x [tokens, 2 n] bf16 = gate, up -> out [tokens, n]: SwiGLU with both limited to 7
void magi2_swiglu(sycl::queue* q, const bf16* x, bf16* out, int tokens, int n) {
  launch(q, tokens, 1, [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
    const size_t at = it.get_global_id(0) * n;
    for (int c = 0; c < n; c += RUN) {
      simd<float, RUN> g = min<float>(load_run(x + 2 * at + c), 7.0f), up = max<float>(min<float>(load_run(x + 2 * at + n + c), 7.0f), -7.0f);
      store_run(out + at + c, g * inv(simd<float, RUN>(exp(simd<float, RUN>(g * -1.702f)) + 1.0f)) * (up + 1.0f));
    }
  });
}

// place [tokens, TOPK]: where each token's rows are in y; out: head h's part of [tokens, HEADS, D] bf16
void magi2_collect(sycl::queue* q, const bf16* y, const int* place, bf16* out, int tokens) {
  q->parallel_for(sycl::range<1>(tokens), [=](sycl::id<1> i) SYCL_ESIMD_KERNEL {
    simd<int, TOPK> p = block_load<int, TOPK>(place + i[0] * TOPK, properties{alignment<4>});
    for (int c = 0; c < D; c += 256) {
      simd<float, 256> s = 0;
      for (int j = 0; j < TOPK; ++j) {
        simd<u32, 256> wide = block_load<uint16_t, 256>(reinterpret_cast<const uint16_t*>(y + int64_t(p[j]) * D + c), properties{alignment<64>});
        wide <<= 16;
        s += wide.bit_cast_view<float>().read();
      }
      simd<bf16, 256> b = s;
      block_store<uint64_t, 64>(reinterpret_cast<uint64_t*>(out + i[0] * HEADS * D + c), b.bit_cast_view<uint64_t>().read());
    }
  });
}

// s [tokens, STREAMS, C] bf16, proj [STREAMS * C, 32], bias [32] (24 used) -> x [tokens, C] bf16: the branch's input,
// gates [tokens, 32]: 4 in, 4 out, the 4 x 4 mix of the streams
void magi2_mix_in(sycl::queue* q, const bf16* s, const float* proj, const float* bias, bf16* x, float* gates, int tokens) {
  constexpr auto BF = xmx::dpas_argument_type::bf16;
  constexpr int N = 32, THREADS = 16, ALL = STREAMS * C;  // a group has N tokens; its threads share the columns, then the tokens
  constexpr properties CACHED{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};
  launch(q, (tokens + N - 1) / N, THREADS, [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
    slm_init<THREADS * N * 128>();
    const int t = it.get_group(0) * N, rows = std::min(N, tokens - t), me = it.get_local_id(0);
    const bf16* mine = s + size_t(t) * ALL;
    simd<float, 128> h[N / 8][2];  // of 8 tokens each 16 sums; the 25th is the sum of squares
    simd<float, 16> power[N];
    each<N / 8>([&](auto m) { h[m][0] = h[m][1] = 0; });
    each<N>([&](auto r) { power[r] = 0; });
    for (int c = ALL / THREADS * me; c < ALL / THREADS * (me + 1); c += 32) {
      simd<u32, N * 16> v;
      each<N, 16>([&](auto r) {
        v.template select<256, 1>(r * 16) = load_2d<u32, 16, 16>(reinterpret_cast<const u32*>(mine), ALL * 2 - 1, rows - 1, ALL * 2 - 1, c / 2, r, CACHED);
      });
      each<N>([&](auto r) {
        simd<u32, 16> two = v.template select<16, 1>(r * 16), low = two << 16, high = two & 0xFFFF0000;
        simd<float, 16> x0 = low.bit_cast_view<float>(), x1 = high.bit_cast_view<float>();
        power[r] += x0 * x0;
        power[r] += x1 * x1;
      });
      each<2>([&](auto half) {
        simd<float, 32> row[16];
        each<16>([&](auto i) { row[i] = block_load<float, 32>(proj + (c + half * 16 + i) * 32, properties{alignment<64>}); });
        each<2>([&](auto) {  // proj is the sum of two bf16 matrices
          simd<u32, 128> w[2];  // [8 pairs of columns] [16 sums]
          each<8>([&](auto i) {
            simd<uint16_t, 64> pair;
            each<2>([&](auto j) {
              simd<bf16, 32> near = row[i * 2 + j];
              row[i * 2 + j] -= simd<float, 32>(near);
              pair.template select<32, 2>(j) = near.template bit_cast_view<uint16_t>();
            });
            each<2>([&](auto k) { w[k].template select<16, 1>(i * 16) = pair.template bit_cast_view<u32>().template select<16, 1>(k * 16); });
          });
          each<N / 8>([&](auto m) {
            simd<u32, 64> x8 = v.template bit_cast_view<u32, N, 16>().template select<8, 1, 8, 1>(m * 8, half * 8);
            each<2>([&](auto k) { h[m][k] = xmx::dpas<8, 8, float, float, u32, u32, BF, BF>(h[m][k], w[k], x8); });
          });
        });
      });
    }
    each<N>([&](auto r) { h[r / 8][1][r % 8 * 16 + 8] = reduce<float>(power[r], std::plus<>()); });
    each<N / 8>([&](auto m) { each<2>([&](auto k) { slm_block_store<float, 128>((me * (N / 8) * 2 + m * 2 + k) * 512, h[m][k]); }); });
    barrier();
    const simd<float, 32> b = block_load<float, 32>(bias, properties{alignment<4>});
    for (int r = N / THREADS * me; r < std::min(N / THREADS * (me + 1), rows); ++r) {
      simd<float, 32> sum = 0;
      each<THREADS>([&](auto i) {
        each<2>([&](auto k) { sum.template select<16, 1>(k * 16) += slm_block_load<float, 16>((i * (N / 8) * 2 + r / 8 * 2 + k) * 512 + r % 8 * 64); });
      });
      const float mean = float(sum[24]) / ALL;
      simd<float, 32> logits = sum * rsqrt<float>(mean + 1e-6f) + b, gate = sigmoid(logits);
      gate.template select<4, 1>(4) *= 2.0f;
      gate.template select<16, 1>(8) = balance(logits.template select<16, 1>(8));
      block_store<float, 32>(gates + size_t(t + r) * 32, gate, properties{alignment<64>});
      for (int c = 0; c < C; c += RUN) {
        simd<float, RUN> out = 0;
        each<STREAMS>([&](auto n) { out += load_run(mine + (size_t(r) * STREAMS + n) * C + c) * gate.template replicate_w<RUN, 1>(n); });
        store_run(x + size_t(t + r) * C + c, out);
      }
    }
  });
}

// s = mix @ s + out gate * y, in place; y [tokens, C] bf16: the branch's output
void magi2_mix_out(sycl::queue* q, bf16* s, const bf16* y, const float* gates, int tokens) {
  launch(q, tokens, 1, [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
    const size_t t = it.get_global_id(0);
    const simd<float, 32> gate = block_load<float, 32>(gates + t * 32, properties{alignment<64>});
    for (int c = 0; c < C; c += RUN) {
      simd<float, RUN> v[STREAMS], branch = load_run(y + t * C + c);
      each<STREAMS>([&](auto n) { v[n] = load_run(s + (t * STREAMS + n) * C + c); });
      each<STREAMS>([&](auto n) {
        simd<float, RUN> sum = branch * gate.template replicate_w<RUN, 1>(4 + n);
        each<STREAMS>([&](auto m) { sum += v[m] * gate.template replicate_w<RUN, 1>(8 + 4 * n + m); });
        store_run(s + (t * STREAMS + n) * C + c, sum);
      });
    }
  });
}
}
