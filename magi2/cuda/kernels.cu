// MAGI-2 on NVIDIA cards with INT8 tensor cores (sm_80 and newer); __init__.py compiles this file with NVRTC.
// Experts: a block decodes a slice of one expert to INT8 in shared memory and multiplies all its tokens by it.
// Order per layer: score, count, plan, place, rotate, then per head: gather, gemm13, rotate2, gemm2, collect.
typedef unsigned int u32;
typedef unsigned short u16;
typedef long long i64;

constexpr int D = 512, FF = 2048, HEADS = 16, EXPERTS = 256, TOPK = 8;
constexpr int STREAMS = 4, C = 6144;                // the residual streams of a token
constexpr int Q_HEADS = 64, KV_HEADS = 8, HEAD = 128;  // attention
constexpr u32 ALL = 0xFFFFFFFF;

struct Matrix {        // one expert's w13 or w2
  const u32* words;    // [N / 16, K / 16, words per tile]
  const float* scale;  // [N]
  int code;
  float step;          // weight of one INT8 step
};
struct Share {         // the rows of one expert among a head's rows
  int expert, first, rows;
};

// bf16 pairs
__device__ __forceinline__ float low(u32 w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float high(u32 w) { return __uint_as_float(w & 0xFFFF0000); }
__device__ __forceinline__ u32 nearest(float v) {
  const u32 u = __float_as_uint(v);
  return u + 0x7FFF + (u >> 16 & 1);
}
__device__ __forceinline__ u32 pair(float a, float b) { return nearest(a) >> 16 | (nearest(b) & 0xFFFF0000); }

// v rounded to an integer, in the low bits
__device__ __forceinline__ u32 whole(float v) { return __float_as_uint(v + 12582912.0f); }

__device__ __forceinline__ float warp_max(float v) {
  for (int s = 1; s < 32; s *= 2) v = fmaxf(v, __shfl_xor_sync(ALL, v, s));
  return v;
}
__device__ __forceinline__ float warp_sum(float v) {
  for (int s = 1; s < 32; s *= 2) v += __shfl_xor_sync(ALL, v, s);
  return v;
}
__device__ __forceinline__ float sigmoid(float v) { return 1.0f / (1.0f + expf(-v)); }
__device__ __forceinline__ float swiglu7(float gate, float up) {
  gate = fminf(gate, 7.0f);
  return gate * sigmoid(1.702f * gate) * (fmaxf(fminf(up, 7.0f), -7.0f) + 1.0f);
}

// INT8 rows are kept so that a thread's part of two tensor core steps (64 columns) is one uint4: where dword i of a row is
__device__ __forceinline__ int place_of(int i) { return i / 16 * 16 + i % 4 * 4 + i % 16 / 4; }

// c += a @ b: 16 x 32 and 32 x 8, a thread has parts of rows g and g + 8 of a and of column g of b (g = lane / 4)
#define MMA(A_TYPE, c, a0, a1, a2, a3, b0, b1)                                                                          \
  asm("mma.sync.aligned.m16n8k32.row.col.s32." A_TYPE ".s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" \
      : "+r"((c)[0]), "+r"((c)[1]), "+r"((c)[2]), "+r"((c)[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1))

// ---- FITQ 2.0 ----

enum Mode { Q2, Q3, U4 };
struct Spec {
  int V, stride, state, fine, words, coarse, delta;
  Mode mode;
  int twice;  // INT8 weight = q * (1 + twice) - centre
  u32 bias;   // 0x80 - centre in every byte
};
template <int> struct Code;
template <> struct Code<0> { static constexpr Spec S = {8, 8, 32, 0, 8, 8, 0, U4, 1, 0x71717171}; };     // fq1
template <> struct Code<1> { static constexpr Spec S = {4, 7, 32, 0, 14, 14, 0, Q2, 0, 0x71717171}; };   // fq1p75
template <> struct Code<2> { static constexpr Spec S = {4, 8, 32, 0, 16, 16, 0, Q3, 1, 0x53535353}; };   // fq2
template <> struct Code<3> { static constexpr Spec S = {4, 10, 32, 0, 20, 20, 0, Q3, 1, 0x53535353}; };  // fq2p5
template <> struct Code<4> { static constexpr Spec S = {4, 8, 32, 1, 24, 16, 3, Q2, 0, 0x6D6D6D6D}; };   // fq3
template <> struct Code<5> { static constexpr Spec S = {4, 6, 24, 2, 28, 12, 2, Q2, 0, 0x6B6B6B6B}; };   // fq3p5
template <> struct Code<6> { static constexpr Spec S = {4, 8, 32, 2, 32, 16, 2, Q3, 1, 0x47474747}; };   // fq4
template <> struct Code<7> { static constexpr Spec S = {4, 10, 32, 2, 36, 20, 2, Q3, 1, 0x47474747}; };  // fq4p5
__constant__ u32 K0[4] = {0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423};
__constant__ u32 K1[4] = {0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37};

// The 16 INT8 weights in row n of tile number `tile`, as 4 dwords
template <int CODE>
__device__ void decode(const u32* words, int tile, int n, u32* out) {
  constexpr Spec S = Code<CODE>::S;
  constexpr int per = S.V / 4;
  constexpr u32 LOW = 0x0F0F0F0F;
  const u32* w = words + tile * S.words;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int step = (4 * n + q) / per, bit = (step + 1) * S.stride - S.state + 32, at = bit >> 5;
    // the stream is a ring: its last word also comes first
    const u32 first = w[at ? at - 1 : S.coarse - 1], second = at < S.coarse ? w[at] : 0;
    const u32 state = __funnelshift_l(second, first, bit & 31) >> (32 - S.state);
    u32 v = state * K0[step & 3];
    if (S.mode == U4) {
      v = (q % per ? v >> 4 : v) & LOW;
    } else {
      v = (v & LOW) + (v >> 4 & LOW);
      if (S.mode == Q3) v += state * K1[step & 3] & LOW;
    }
    if (S.fine == 1) v += (w[S.coarse + step / 8] >> step % 8 & 0x01010101) << S.delta;
    if (S.fine == 2) v += (w[S.coarse + n] >> 2 * q & 0x03030303) << S.delta;
    if (S.twice) v <<= 1;
    out[q] = v + S.bias ^ 0x80808080;
  }
}
__device__ __forceinline__ void decode_any(int code, const u32* words, int tile, int n, u32* out) {
  switch (code) {
    case 0: return decode<0>(words, tile, n, out);
    case 1: return decode<1>(words, tile, n, out);
    case 2: return decode<2>(words, tile, n, out);
    case 3: return decode<3>(words, tile, n, out);
    case 4: return decode<4>(words, tile, n, out);
    case 5: return decode<5>(words, tile, n, out);
    case 6: return decode<6>(words, tile, n, out);
    default: return decode<7>(words, tile, n, out);
  }
}

// ---- Rotation and INT8 rounding of the activations ----

// One row of bf16 -> sign flips, Hadamard blocks of ROT, INT8 with one scale per row. One warp.
template <int N, int ROT>
__device__ __forceinline__ void rotate_row(const u32* in, const u32* signs, u32* out, float* scale, float weight) {
  constexpr int MINE = N / 32, PER = ROT / 32;  // a thread has PER neighbouring columns of each block
  const int lane = threadIdx.x % 32;
  float x[MINE], top = 0;
#pragma unroll
  for (int i = 0; i < MINE; i += 2) {
    const int col = i / PER * ROT + lane * PER + i % PER;
    const u32 w = in[col / 2], flip = signs[col / 32] >> col % 32;
    x[i] = __uint_as_float(w << 16 ^ flip << 31);
    x[i + 1] = __uint_as_float((w & 0xFFFF0000) ^ (flip >> 1) << 31);
  }
#pragma unroll
  for (int h = 1; h < PER; h *= 2)
#pragma unroll
    for (int i = 0; i < MINE; ++i)
      if (!(i & h)) {
        const float a = x[i], b = x[i + h];
        x[i] = a + b;
        x[i + h] = a - b;
      }
#pragma unroll
  for (int h = 1; h < 32; h *= 2)
#pragma unroll
    for (int i = 0; i < MINE; ++i) {
      const float other = __shfl_xor_sync(ALL, x[i], h);
      x[i] = lane & h ? other - x[i] : x[i] + other;
    }
#pragma unroll
  for (int i = 0; i < MINE; ++i) top = fmaxf(top, fabsf(x[i]));
  constexpr float norm = ROT == 1024 ? 0.03125f : 0.04419417382415922f;
  const float peak = fmaxf(warp_max(top) * norm, 1e-8f), mul = norm * (127.0f / peak);
#pragma unroll
  for (int i = 0; i < MINE; i += 4) {
    const int col = i / PER * ROT + lane * PER + i % PER;
    out[place_of(col / 4)] = whole(x[i] * mul) & 0xFF | (whole(x[i + 1] * mul) & 0xFF) << 8 |
                             (whole(x[i + 2] * mul) & 0xFF) << 16 | whole(x[i + 3] * mul) << 24;
  }
  if (lane == 0) *scale = peak / 127.0f * weight;
}

// ---- Grouped INT8 matrix product ----

// a [rows, K] sorted by expert. GATED: gate and up halves of w13, SwiGLU7, bf16 [rows, FF]. Otherwise w2: bf16 [rows, D].
template <int K, int SLICE, bool GATED>
__device__ __forceinline__ void gemm(const Matrix* bank, const Share* plan, const uint4* a, const float* a_scale, u32* out) {
  extern __shared__ uint4 w8[];  // [SLICE, K / 16]
  constexpr int OUT = GATED ? SLICE / 2 : SLICE, WIDE = GATED ? FF : D, SLICES = WIDE / OUT, GROUPS = SLICE / 8;
  const int slice = blockIdx.x % SLICES;
  const Share job = plan[blockIdx.x / SLICES];
  if (job.rows == 0) return;
  const Matrix m = bank[job.expert];

  for (int i = threadIdx.x; i < SLICE * K / 16; i += blockDim.x) {
    const int r = i / (K / 16), c = i % (K / 16), row = slice * OUT + (r < OUT ? r : r - OUT + FF);
    u32 v[4];
    decode_any(m.code, m.words, row / 16 * (K / 16) + c, row % 16, v);
#pragma unroll
    for (int q = 0; q < 4; ++q) reinterpret_cast<u32*>(w8 + r * (K / 16))[place_of(4 * c + q)] = v[q];
  }
  __syncthreads();

  const int g = threadIdx.x % 32 / 4, t = threadIdx.x % 4;
  for (int at = threadIdx.x / 32 * 32; at < job.rows; at += blockDim.x) {  // a warp takes 32 rows at a time
    int acc[GROUPS][2][4] = {}, row[4];
    const uint4* x[4];
    uint4 next[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      row[i] = job.first + min(at + 8 * i + g, job.rows - 1);
      x[i] = a + i64(row[i]) * (K / 16) + t;
      next[i] = x[i][0];
    }
    for (int k = 0; k < K / 16; k += 4) {
      uint4 now[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        now[i] = next[i];
        next[i] = x[i][min(k + 4, K / 16 - 4)];  // on its way while this part is multiplied
      }
#pragma unroll
      for (int n = 0; n < GROUPS; ++n) {
        const uint4 w = w8[(8 * n + g) * (K / 16) + k + t];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          MMA("s8", acc[n][i], now[2 * i].x, now[2 * i + 1].x, now[2 * i].y, now[2 * i + 1].y, w.x, w.y);
          MMA("s8", acc[n][i], now[2 * i].z, now[2 * i + 1].z, now[2 * i].w, now[2 * i + 1].w, w.z, w.w);
        }
      }
    }
    float s[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) s[i] = a_scale[row[i]] * m.step;
#pragma unroll
    for (int n = 0; n < OUT / 8; ++n) {
      const int col = slice * OUT + 8 * n + 2 * t;
      const float s0 = m.scale[col], s1 = m.scale[col + 1];
      float u0, u1;
      if (GATED) u0 = m.scale[FF + col], u1 = m.scale[FF + col + 1];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int* v = acc[n][i / 2] + i % 2 * 2;
        float y0 = v[0] * (s0 * s[i]), y1 = v[1] * (s1 * s[i]);
        if (GATED) {
          const int* u = acc[n + OUT / 8][i / 2] + i % 2 * 2;
          y0 = swiglu7(y0, u[0] * (u0 * s[i]));
          y1 = swiglu7(y1, u[1] * (u1 * s[i]));
        }
        if (at + 8 * i + g < job.rows) out[i64(row[i]) * (WIDE / 2) + col / 2] = pair(y0, y1);
      }
    }
  }
}

extern "C" {

// x [tokens, HEADS, D] bf16, signs [HEADS, D / 32] -> a INT8 of the same shape, scale [tokens, HEADS]
__global__ void rotate(const u32* x, const u32* signs, u32* a, float* scale, int tokens) {
  const int h = threadIdx.x / 32;
  const i64 i = i64(blockIdx.x) * HEADS + h;
  rotate_row<D, D>(x + i * (D / 2), signs + h * (D / 32), a + i * (D / 4), scale + i, 1.0f);
}

// x [tokens, HEADS, D] bf16, router [HEADS, D, EXPERTS], bias [HEADS, EXPERTS] -> ids and prob [HEADS, tokens, TOPK]
__global__ void score(const uint4* x, const float4* router, const float* bias, int* ids, float* prob, int tokens) {
  const int lane = threadIdx.x % 32, blocks = (tokens + 7) / 8, job = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int h = job / blocks, first = job % blocks * 8;  // a warp scores 8 tokens of a head, a thread has 8 of the experts
  if (h >= HEADS) return;
  float sum[8][8] = {};
  for (int c = 0; c < D; c += 8) {
    u32 v[8][4];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const uint4 u = x[(i64(min(first + r, tokens - 1)) * HEADS + h) * (D / 8) + c / 8];
      v[r][0] = u.x, v[r][1] = u.y, v[r][2] = u.z, v[r][3] = u.w;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float4* w = router + (h * D + c + j) * (EXPERTS / 4) + 2 * lane;
      const float4 w0 = w[0], w1 = w[1];
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const float f = j % 2 ? high(v[r][j / 2]) : low(v[r][j / 2]);
        sum[r][0] += w0.x * f, sum[r][1] += w0.y * f, sum[r][2] += w0.z * f, sum[r][3] += w0.w * f;
        sum[r][4] += w1.x * f, sum[r][5] += w1.y * f, sum[r][6] += w1.z * f, sum[r][7] += w1.w * f;
      }
    }
  }
  for (int r = 0; r < 8 && first + r < tokens; ++r) {
    float p[8], v[8], best[TOPK], total = 0;
    int id[TOPK];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      p[i] = sigmoid(sum[r][i]);
      v[i] = p[i] + bias[h * EXPERTS + lane * 8 + i];
    }
#pragma unroll 1
    for (int k = 0; k < TOPK; ++k) {
      float top = v[0], mine = 0;
#pragma unroll
      for (int i = 1; i < 8; ++i) top = fmaxf(top, v[i]);
      top = warp_max(top);
      int e = EXPERTS;
#pragma unroll
      for (int i = 7; i >= 0; --i)
        if (v[i] == top) e = lane * 8 + i;
#pragma unroll
      for (int s = 1; s < 32; s *= 2) e = min(e, __shfl_xor_sync(ALL, e, s));
#pragma unroll
      for (int i = 0; i < 8; ++i)
        if (lane * 8 + i == e) mine = p[i], v[i] = -1e30f;
      id[k] = e;
      best[k] = __shfl_sync(ALL, mine, e / 8);
      total += best[k];
    }
    if (lane < TOPK) {
      const i64 at = (i64(h) * tokens + first + r) * TOPK + lane;
      ids[at] = id[lane];
      prob[at] = best[lane] * (5.16f / fmaxf(total, 1e-12f));
    }
  }
}

// ids -> how many rows each expert has: counts [HEADS, EXPERTS], zero before
__global__ void count(const int* ids, int* counts, int tokens) {
  const i64 i = i64(blockIdx.x) * blockDim.x + threadIdx.x, rows = i64(tokens) * TOPK;
  if (i < HEADS * rows) atomicAdd(counts + i / rows * EXPERTS + ids[i], 1);
}

// counts -> plan [HEADS, EXPERTS], the largest share first; counts become the first row of each expert
__global__ void plan(int* counts, Share* plan, int tokens) {
  int* mine = counts + blockIdx.x * EXPERTS;
  const int e = threadIdx.x, rows = mine[e];
  int first = 0, rank = 0;
  for (int i = 0; i < EXPERTS; ++i) {
    const int n = mine[i];
    if (i < e) first += n;
    if (n > rows || (n == rows && i < e)) ++rank;
  }
  __syncthreads();
  plan[blockIdx.x * EXPERTS + rank] = {e, first, rows};
  mine[e] = first;
}

// ids, prob, starts (counts after plan) -> the token and weight of each row [HEADS, rows], and each token's rows (place, like ids)
__global__ void place(const int* ids, const float* prob, int* starts, int* order, float* weight, int* place, int tokens) {
  const i64 i = i64(blockIdx.x) * blockDim.x + threadIdx.x, rows = i64(tokens) * TOPK;
  if (i >= HEADS * rows) return;
  const i64 h = i / rows, row = atomicAdd(starts + h * EXPERTS + ids[i], 1);
  order[h * rows + row] = i % rows / TOPK;
  weight[h * rows + row] = prob[i];
  place[i] = row;
}

// order [rows]: the token of each routed row, sorted by expert -> those rows of a and scale (head h's part of rotate's output)
__global__ void gather(const uint4* a, const float* scale, const int* order, uint4* sorted, float* sorted_scale, int rows) {
  const int i = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (i >= rows) return;
  const i64 t = order[i];
  sorted[i64(i) * (D / 16) + lane] = a[t * HEADS * (D / 16) + lane];
  if (lane == 0) sorted_scale[i] = scale[t * HEADS];
}

// a [rows, D] INT8, scale [rows] -> hidden [rows, FF] bf16
__global__ void gemm13(const Matrix* bank, const Share* plan, const uint4* a, const float* scale, u32* hidden) {
  gemm<D, 64, true>(bank, plan, a, scale, hidden);
}

// hidden, signs [FF / 32], prob [rows] -> a INT8 [rows, FF], scale [rows] times the routing weight
__global__ void rotate2(const u32* hidden, const u32* signs, const float* prob, u32* a, float* scale, int rows) {
  const i64 i = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (i < rows) rotate_row<FF, 1024>(hidden + i * (FF / 2), signs, a + i * (FF / 4), scale + i, prob[i]);
}

// a [rows, FF] INT8, scale [rows] -> y [rows, D] bf16
__global__ void gemm2(const Matrix* bank, const Share* plan, const uint4* a, const float* scale, u32* y) {
  gemm<FF, 32, false>(bank, plan, a, scale, y);
}

// place [tokens, TOPK]: where each token's rows are in y; out: head h's part of [tokens, HEADS, D] bf16
__global__ void collect(const uint4* y, const int* place, uint4* out, int tokens) {
  const int i = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (i >= tokens) return;
#pragma unroll
  for (int c = lane; c < D / 8; c += 32) {
    float s[8] = {};
#pragma unroll
    for (int j = 0; j < TOPK; ++j) {
      const uint4 v = y[i64(place[i64(i) * TOPK + j]) * (D / 8) + c];
      s[0] += low(v.x), s[1] += high(v.x), s[2] += low(v.y), s[3] += high(v.y);
      s[4] += low(v.z), s[5] += high(v.z), s[6] += low(v.w), s[7] += high(v.w);
    }
    out[i64(i) * HEADS * (D / 8) + c] = make_uint4(pair(s[0], s[1]), pair(s[2], s[3]), pair(s[4], s[5]), pair(s[6], s[7]));
  }
}

// ---- Residual mixes (manifold-constrained hyper-connections) ----

// s [tokens, STREAMS * C] bf16, proj [STREAMS * C, 32], bias [32] (24 used) -> x [tokens, C] bf16: the branch's input,
// gates [tokens, 32]: 4 in, 4 out, the 4 x 4 mix of the streams made doubly stochastic by 20 rounds of Sinkhorn-Knopp
__global__ void mix_in(const u32* s, const float4* proj, const float* bias, u32* x, float* gates, int tokens) {
  constexpr int N = 4, ALL_C = STREAMS * C;  // a warp takes N tokens: they share the loads of proj
  const int lane = threadIdx.x % 32, first = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * N;
  if (first >= tokens) return;
  const u32* mine[N];
  float h[N][24] = {}, power[N] = {};
#pragma unroll
  for (int r = 0; r < N; ++r) mine[r] = s + i64(min(first + r, tokens - 1)) * (ALL_C / 2);
  for (int c = lane; c < ALL_C; c += 32) {
    float w[24];
#pragma unroll
    for (int j = 0; j < 6; ++j) {
      const float4 v = proj[c * 8 + j];
      w[4 * j] = v.x, w[4 * j + 1] = v.y, w[4 * j + 2] = v.z, w[4 * j + 3] = v.w;
    }
#pragma unroll
    for (int r = 0; r < N; ++r) {
      const u32 two = mine[r][c / 2];
      const float v = c % 2 ? high(two) : low(two);
      power[r] += v * v;
#pragma unroll
      for (int j = 0; j < 24; ++j) h[r][j] += w[j] * v;
    }
  }
#pragma unroll 1
  for (int r = 0; r < N; ++r) {
    if (first + r >= tokens) return;
    const float norm = rsqrtf(warp_sum(power[r]) / ALL_C + 1e-6f);
    float gate[24];
#pragma unroll
    for (int j = 0; j < 24; ++j) gate[j] = warp_sum(h[r][j]) * norm + bias[j];
#pragma unroll
    for (int j = 0; j < 8; ++j) gate[j] = sigmoid(gate[j]) * (j < 4 ? 1.0f : 2.0f);
    float* m = gate + 8;
    auto rows = [&] {
#pragma unroll
      for (int i = 0; i < 16; i += 4) {
        const float f = 1.0f / (m[i] + m[i + 1] + m[i + 2] + m[i + 3]);
        m[i] *= f, m[i + 1] *= f, m[i + 2] *= f, m[i + 3] *= f;
      }
    };
#pragma unroll
    for (int i = 0; i < 16; i += 4) {
      const float top = fmaxf(fmaxf(m[i], m[i + 1]), fmaxf(m[i + 2], m[i + 3]));
#pragma unroll
      for (int j = 0; j < 4; ++j) m[i + j] = expf(m[i + j] - top);
    }
    rows();
#pragma unroll
    for (int i = 0; i < 16; ++i) m[i] += 1e-12f;
#pragma unroll 1
    for (int n = 0; n < 20; ++n) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float f = 1.0f / (m[i] + m[i + 4] + m[i + 8] + m[i + 12]);
        m[i] *= f, m[i + 4] *= f, m[i + 8] *= f, m[i + 12] *= f;
      }
      rows();
    }
    if (lane == 0)
#pragma unroll
      for (int j = 0; j < 24; ++j) gates[i64(first + r) * 32 + j] = gate[j];
    for (int c = lane; c < C / 2; c += 32) {
      float a = 0, b = 0;
#pragma unroll
      for (int n = 0; n < STREAMS; ++n) {
        const u32 v = mine[r][n * (C / 2) + c];
        a += gate[n] * low(v), b += gate[n] * high(v);
      }
      x[i64(first + r) * (C / 2) + c] = pair(a, b);
    }
  }
}

// s = mix @ s + out gate * y, in place; y [tokens, C] bf16: the branch's output
__global__ void mix_out(u32* s, const u32* y, const float* gates, int tokens) {
  const i64 i = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (i >= tokens) return;
  float out[STREAMS], mix[STREAMS][STREAMS];
#pragma unroll
  for (int n = 0; n < STREAMS; ++n) {
    out[n] = gates[i * 32 + 4 + n];
#pragma unroll
    for (int m = 0; m < STREAMS; ++m) mix[n][m] = gates[i * 32 + 8 + 4 * n + m];
  }
  s += i * (STREAMS * C / 2);
  for (int c = threadIdx.x % 32; c < C / 2; c += 32) {
    const u32 branch = y[i * (C / 2) + c];
    u32 v[STREAMS];
#pragma unroll
    for (int n = 0; n < STREAMS; ++n) v[n] = s[n * (C / 2) + c];
#pragma unroll
    for (int n = 0; n < STREAMS; ++n) {
      float a = out[n] * low(branch), b = out[n] * high(branch);
#pragma unroll
      for (int m = 0; m < STREAMS; ++m) a += mix[n][m] * low(v[m]), b += mix[n][m] * high(v[m]);
      s[n * (C / 2) + c] = pair(a, b);
    }
  }
}

// ---- Trunk ----

// x [tokens, C] bf16, w [C] -> out: RMS norm
__global__ void rms_norm(const u32* x, const float2* w, u32* out, int tokens) {
  const i64 i = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (i >= tokens) return;
  const int lane = threadIdx.x % 32;
  float power = 0;
  x += i * (C / 2);
  for (int c = lane; c < C / 2; c += 32) {
    const u32 v = x[c];
    power += low(v) * low(v) + high(v) * high(v);
  }
  power = rsqrtf(warp_sum(power) / C + 1e-6f);
  for (int c = lane; c < C / 2; c += 32) {
    const u32 v = x[c];
    out[i * (C / 2) + c] = pair(low(v) * power * w[c].x, high(v) * power * w[c].y);
  }
}

// x [tokens, 2 * n]: gate and up -> out [tokens, n], bf16
__global__ void swiglu(const u32* x, u32* out, int tokens, int n) {
  const i64 i = i64(blockIdx.x) * blockDim.x + threadIdx.x, row = i / (n / 2), c = i % (n / 2);
  if (row >= tokens) return;
  const u32 g = x[row * n + c], u = x[row * n + n / 2 + c];
  out[i] = pair(swiglu7(low(g), low(u)), swiglu7(high(g), high(u)));
}

// q [tokens, ALL_HEADS, HEAD] bf16, w [HEAD], rope [tokens, 96] = sin, cos -> RMS norm of each head, rotation of its first
// 96 channels, INT8 [Q_HEADS, all, HEAD] and scale [Q_HEADS, all] from row `at` on
__global__ void queries(const u32* q, const float* w, const float* rope, u32* q8, float* scale, int tokens, int all, int at) {
  const int job = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
  const i64 h = job % Q_HEADS, i = job / Q_HEADS;
  if (i >= tokens) return;
  const u32* x = q + (i * Q_HEADS + h) * (HEAD / 2);
  float v[4], power = 0, top = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const u32 two = x[2 * lane + j / 2];
    const float f = j % 2 ? high(two) : low(two);
    power += f * f;
    v[j] = f * w[4 * lane + j];
  }
  power = rsqrtf(warp_sum(power) / HEAD + 1e-6f);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int c = 4 * lane + j;
    if (c < 96) {  // channels c and c + 48 turn together
      const int other = c < 48 ? c + 48 : c - 48, angle = c < 48 ? c : other;
      const u32 two = x[other / 2];
      const float o = (other % 2 ? high(two) : low(two)) * w[other], sine = rope[i * 96 + angle], cosine = rope[i * 96 + 48 + angle];
      v[j] = v[j] * cosine + (c < 48 ? -o : o) * sine;
    }
    v[j] *= power;
    top = fmaxf(top, fabsf(v[j]));
  }
  top = fmaxf(warp_max(top), 1e-8f);
  const float mul = 127.0f / top;
  const i64 row = h * all + at + i;
  q8[row * (HEAD / 4) + place_of(lane)] =
      whole(v[0] * mul) & 0xFF | (whole(v[1] * mul) & 0xFF) << 8 | (whole(v[2] * mul) & 0xFF) << 16 | whole(v[3] * mul) << 24;
  if (lane == 0) scale[row] = top / 127.0f;
}

// Attention with INT8 q, k and v; the keys had their mean taken off. The probabilities are rounded to 8 bits per query and
// tile of 128 keys, against the tile's largest one. Head group kv: 8 query heads that share keys and values.
// q8 [Q_HEADS, tokens, HEAD], q_scale [Q_HEADS, tokens]; k8 [KV_HEADS, tiles * 128, HEAD], k_scale [KV_HEADS, tiles];
// mean [KV_HEADS, HEAD]; v8 [KV_HEADS, tiles, HEAD, 128 keys], v_scale [KV_HEADS, HEAD]; sinks [Q_HEADS]: logit of the
// key that each head can look at instead; gate [tokens, Q_HEADS] -> out [tokens, Q_HEADS, HEAD] bf16
__global__ void attend(const uint4* q8, const float* q_scale, const uint4* k8, const float* k_scale, const float* mean, const uint4* v8,
                       const float* v_scale, const float* sinks, const float* gate, u32* out, int tokens, int kv) {
  constexpr int T = 128, HEADS_PER = Q_HEADS / KV_HEADS;
  constexpr float LOGIT = 1.4426950408889634f / 11.313708498984761f;  // log2(e) / sqrt(HEAD)
  extern __shared__ u32 p8[];                                       // [16 rows, T keys] in 8 bits
  const int lane = threadIdx.x, g = lane / 4, t = lane % 4, jobs = (tokens + 15) / 16, tiles = (tokens + T - 1) / T;
  const int h = kv * HEADS_PER + blockIdx.x / jobs, first = blockIdx.x % jobs * 16;
  const int row[2] = {min(first + g, tokens - 1), min(first + g + 8, tokens - 1)};
  k8 += i64(kv) * tiles * T * (HEAD / 16);
  v8 += i64(kv) * tiles * HEAD * (T / 16);

  uint4 q[2][2];
  float unit[2], shift[2], sum[2] = {}, o[HEAD / 8][4] = {};
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const uint4* mine = q8 + (i64(h) * tokens + row[r]) * (HEAD / 16);
    q[r][0] = mine[t], q[r][1] = mine[4 + t];
    unit[r] = q_scale[i64(h) * tokens + row[r]] * LOGIT;
    // what taking the mean off the keys took off the logits; a group of 4 threads adds up a row
    float s = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const u32 part[4] = {q[r][i].x, q[r][i].y, q[r][i].z, q[r][i].w};
#pragma unroll
      for (int j = 0; j < 16; ++j) s += float(int(part[j / 4] << 24 - j % 4 * 8) >> 24) * mean[kv * HEAD + i * 64 + j / 4 * 16 + t * 4 + j % 4];
    }
    s += __shfl_xor_sync(ALL, s, 1);
    s += __shfl_xor_sync(ALL, s, 2);
    shift[r] = s * unit[r];
  }

  for (int tile = 0; tile < tiles; ++tile) {
    int s[T / 8][4] = {}, top[2] = {-(1 << 30), -(1 << 30)};
    const uint4* k = k8 + tile * T * (HEAD / 16) + g * (HEAD / 16) + t;
#pragma unroll
    for (int j = 0; j < T / 8; ++j) {
      const uint4 a = k[j * HEAD / 2], b = k[j * HEAD / 2 + 4];
      MMA("s8", s[j], q[0][0].x, q[1][0].x, q[0][0].y, q[1][0].y, a.x, a.y);
      MMA("s8", s[j], q[0][0].z, q[1][0].z, q[0][0].w, q[1][0].w, a.z, a.w);
      MMA("s8", s[j], q[0][1].x, q[1][1].x, q[0][1].y, q[1][1].y, b.x, b.y);
      MMA("s8", s[j], q[0][1].z, q[1][1].z, q[0][1].w, q[1][1].w, b.z, b.w);
    }
#pragma unroll
    for (int j = 0; j < T / 8; ++j) {
      top[0] = max(top[0], max(s[j][0], s[j][1]));
      top[1] = max(top[1], max(s[j][2], s[j][3]));
    }
    float peak[2], a[2], b[2], total[2] = {};
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      top[r] = max(top[r], __shfl_xor_sync(ALL, top[r], 1));
      top[r] = max(top[r], __shfl_xor_sync(ALL, top[r], 2));
      a[r] = unit[r] * k_scale[kv * tiles + tile];
      b[r] = -12582912.0f * a[r] - top[r] * a[r];
      peak[r] = exp2f(top[r] * a[r] + shift[r]);
    }
#pragma unroll
    for (int j = 0; j < T / 8; ++j)
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const float x = exp2f(__int_as_float(s[j][2 * r] + 0x4B400000) * a[r] + b[r]);
        const float y = exp2f(__int_as_float(s[j][2 * r + 1] + 0x4B400000) * a[r] + b[r]);
        total[r] += x + y;
        const int dword = 2 * j + t / 2;
        reinterpret_cast<u16*>(p8)[((g + 8 * r) * (T / 4) + place_of(dword)) * 2 + t % 2] = whole(x * 255.0f) & 0xFF | (whole(y * 255.0f) & 0xFF) << 8;
      }
    __syncwarp();
    uint4 p[2][2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      sum[r] += total[r] * peak[r];
      p[r][0] = reinterpret_cast<uint4*>(p8)[(g + 8 * r) * (T / 16) + t];
      p[r][1] = reinterpret_cast<uint4*>(p8)[(g + 8 * r) * (T / 16) + 4 + t];
    }
    __syncwarp();
    const uint4* v = v8 + tile * HEAD * (T / 16) + g * (T / 16) + t;
#pragma unroll
    for (int j = 0; j < HEAD / 8; ++j) {
      const uint4 c = v[j * T / 2], d = v[j * T / 2 + 4];
      int y[4] = {};
      MMA("u8", y, p[0][0].x, p[1][0].x, p[0][0].y, p[1][0].y, c.x, c.y);
      MMA("u8", y, p[0][0].z, p[1][0].z, p[0][0].w, p[1][0].w, c.z, c.w);
      MMA("u8", y, p[0][1].x, p[1][1].x, p[0][1].y, p[1][1].y, d.x, d.y);
      MMA("u8", y, p[0][1].z, p[1][1].z, p[0][1].w, p[1][1].w, d.z, d.w);
      o[j][0] += (__int_as_float(y[0] + 0x4B400000) - 12582912.0f) * peak[0];
      o[j][1] += (__int_as_float(y[1] + 0x4B400000) - 12582912.0f) * peak[0];
      o[j][2] += (__int_as_float(y[2] + 0x4B400000) - 12582912.0f) * peak[1];
      o[j][3] += (__int_as_float(y[3] + 0x4B400000) - 12582912.0f) * peak[1];
    }
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    sum[r] += __shfl_xor_sync(ALL, sum[r], 1);
    sum[r] += __shfl_xor_sync(ALL, sum[r], 2);
    sum[r] -= (tiles * T - tokens) * exp2f(shift[r]);  // the last tile is filled up with keys and values of 0
    if (first + g + 8 * r >= tokens) continue;
    const float f = gate[i64(row[r]) * Q_HEADS + h] / ((sum[r] + expf(sinks[h])) * 255.0f);
#pragma unroll
    for (int j = 0; j < HEAD / 8; ++j) {
      const int c = 8 * j + 2 * t;
      out[(i64(row[r]) * Q_HEADS + h) * (HEAD / 2) + c / 2] =
          pair(o[j][2 * r] * f * v_scale[kv * HEAD + c], o[j][2 * r + 1] * f * v_scale[kv * HEAD + c + 1]);
    }
  }
}
}
