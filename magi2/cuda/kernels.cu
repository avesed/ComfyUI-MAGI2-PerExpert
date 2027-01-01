// MAGI-2 on NVIDIA cards with INT8 tensor cores (sm_80 and newer); __init__.py compiles this file with NVRTC.
// Experts: a block decodes a slice of one expert to INT8 in shared memory and multiplies all its tokens by it.
// Order per layer: score, count, plan, place, rotate, then per head: gather, gemm13, rotate2, gemm2, collect.
typedef unsigned int u32;
typedef unsigned short u16;
typedef long long i64;

constexpr int D = 512, FF = 2048, HEADS = 16, EXPERTS = 256, TOPK = 8;
constexpr int STREAMS = 4, C = 6144;                // the residual streams of a token
constexpr int Q_HEADS = 64, KV_HEADS = 8, HEAD = 128;  // attention
constexpr int GROUP = 512;                           // queries that share virtual keys
constexpr int ROUND = 256;                           // rows that a block of gemm2 takes at once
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
// v * s for |v| < 2^22, cheaper than a conversion
__device__ __forceinline__ float times(int v, float s) { return __int_as_float(v + 0x4B400000) * s - 12582912.0f * s; }
__device__ __forceinline__ float sigmoid(float v) { return 1.0f / (1.0f + expf(-v)); }
__device__ __forceinline__ float swiglu7(float gate, float up) {
  gate = fminf(gate, 7.0f);
  float h;
  asm("tanh.approx.f32 %0, %1;" : "=f"(h) : "f"(0.851f * gate));  // sigmoid(2 x) = (1 + tanh(x)) / 2
  return gate * (0.5f + 0.5f * h) * (fmaxf(fminf(up, 7.0f), -7.0f) + 1.0f);
}

// INT8 rows are kept so that a thread's part of two tensor core steps (64 columns) is one uint4: where dword i of a row is
__device__ __forceinline__ int place_of(int i) { return i / 16 * 16 + i % 4 * 4 + i % 16 / 4; }

// c += a @ b: 16 x 32 and 32 x 8, a thread has parts of rows g and g + 8 of a and of column g of b (g = lane / 4)
#define MMA(A_TYPE, c, a0, a1, a2, a3, b0, b1)                                                                          \
  asm("mma.sync.aligned.m16n8k32.row.col.s32." A_TYPE ".s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" \
      : "+r"((c)[0]), "+r"((c)[1]), "+r"((c)[2]), "+r"((c)[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1))

// c += a @ b in fp16: 16 x 16 and 16 x 8, pairs along the 16; a thread has parts of rows g and g + 8 of a and of column g of b
#define HMMA(c, a, b0, b1) \
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"    \
      : "+f"((c)[0]), "+f"((c)[1]), "+f"((c)[2]), "+f"((c)[3]) : "r"((a)[0]), "r"((a)[1]), "r"((a)[2]), "r"((a)[3]), "r"(b0), "r"(b1))
__device__ __forceinline__ u32 half(float v) {
  u16 h;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
  return h;
}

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

// Rows of 512 INT8 weights into shared memory [SLICE, 32]; row(r): row r of the slice, tiles: tiles in a row of the matrix,
// from: the first tile taken. A thread of the block's THREADS decodes PER pieces of 16 weights; it loads for PORTION of them before it computes.
constexpr int SLICE = 64, WORDS = 32, PORTION = 4;
template <int THREADS, int CODE, class F>
__device__ void decode(const u32* words, int tiles, int from, F row, uint4* out) {
  constexpr Spec S = Code<CODE>::S;
  constexpr int each = S.V / 4, PER = SLICE * WORDS / THREADS;
  constexpr u32 LOW = 0x0F0F0F0F;
  for (int done = 0; done < PER; done += PORTION) {
    u32 high[PORTION], low[PORTION], fine[PORTION];
#pragma unroll
    for (int i = 0; i < PORTION; ++i) {
      const int unit = (done + i) * THREADS + threadIdx.x, r = row(unit / WORDS), n = r % 16;
      const u32* w = words + (r / 16 * tiles + from + unit % WORDS) * S.words;
      // the piece's part of the stream, which is a ring: its last word also comes first
      const int bit = (4 / each * n + 1) * S.stride - S.state + 32, at = bit >> 5;
      const u32 a = w[at ? at - 1 : S.coarse - 1], b = w[min(at, S.coarse - 1)], c = w[min(at + 1, S.coarse - 1)];
      high[i] = __funnelshift_l(b, a, bit), low[i] = __funnelshift_l(c, b, bit);
      fine[i] = S.fine == 1 ? w[S.coarse + n / 2] >> n % 2 * 4 : S.fine == 2 ? w[S.coarse + n] : 0;
    }
#pragma unroll
    for (int i = 0; i < PORTION; ++i) {
      const int unit = (done + i) * THREADS + threadIdx.x, n = row(unit / WORDS) % 16;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int step = 4 / each * n + q / each;
        const u32 state = __funnelshift_l(low[i], high[i], q / each * S.stride) >> (32 - S.state);
        u32 v = state * K0[step & 3];
        if (S.mode == U4) {
          v = (q % each ? v >> 4 : v) & LOW;
        } else {
          v = (v & LOW) + (v >> 4 & LOW);
          if (S.mode == Q3) v += state * K1[step & 3] & LOW;
        }
        if (S.fine) v += (fine[i] >> S.fine * q & (S.fine == 1 ? 0x01010101 : 0x03030303)) << S.delta;
        if (S.twice) v <<= 1;
        reinterpret_cast<u32*>(out + unit / WORDS * WORDS)[place_of(unit % WORDS * 4 + q)] = v + S.bias ^ 0x80808080;
      }
    }
  }
}
template <int THREADS, class F>
__device__ __forceinline__ void decode_any(int code, const u32* words, int tiles, int from, F row, uint4* out) {
  switch (code) {
    case 0: return decode<THREADS, 0>(words, tiles, from, row, out);
    case 1: return decode<THREADS, 1>(words, tiles, from, row, out);
    case 2: return decode<THREADS, 2>(words, tiles, from, row, out);
    case 3: return decode<THREADS, 3>(words, tiles, from, row, out);
    case 4: return decode<THREADS, 4>(words, tiles, from, row, out);
    case 5: return decode<THREADS, 5>(words, tiles, from, row, out);
    case 6: return decode<THREADS, 6>(words, tiles, from, row, out);
    default: return decode<THREADS, 7>(words, tiles, from, row, out);
  }
}

// ---- Rotation and INT8 rounding of the activations ----

// One row of bf16 -> sign flips, Hadamard blocks of ROT, INT8 with one scale per row. One warp.
// SHARED: the block's warps write where others read, so they wait for each other.
template <int N, int ROT, bool SHARED>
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
  if (SHARED) __syncthreads();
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
// The slice does not fit in shared memory for w2: its columns take turns there, and a job has only the rows of one round.
template <int THREADS, int K, int M, bool GATED>  // a warp takes 16 * M rows at a time
__device__ __forceinline__ void gemm(const Matrix* bank, const Share* plan, const uint4* a, const float* a_scale, u32* out) {
  constexpr int COLS = WORDS * 16;
  constexpr int OUT = GATED ? SLICE / 2 : SLICE, WIDE = GATED ? FF : D, SLICES = WIDE / OUT, GROUPS = SLICE / 8;
  extern __shared__ uint4 w8[];  // [SLICE, WORDS]
  const int slice = blockIdx.x % SLICES;
  const Share job = plan[blockIdx.x / SLICES];
  if (job.rows == 0) return;
  const Matrix m = bank[job.expert];

  auto fill = [&](int from) {  // columns from .. from + COLS
    decode_any<THREADS>(m.code, m.words, K / 16, from / 16, [=](int r) { return slice * OUT + (r < OUT ? r : r - OUT + FF); }, w8);
    __syncthreads();
  };
  if (K == COLS) fill(0);

  const int g = threadIdx.x % 32 / 4, t = threadIdx.x % 4;
  for (int at = threadIdx.x / 32 * 16 * M; K > COLS || at < job.rows; at += THREADS / 32 * 16 * M) {
    int acc[GROUPS][M][4] = {}, row[2 * M];
#pragma unroll
    for (int i = 0; i < 2 * M; ++i) row[i] = job.first + min(at + 8 * i + g, job.rows - 1);
#pragma unroll 1
    for (int from = 0; from < K; from += COLS) {
      if (K > COLS) fill(from);
      if (K == COLS || at < job.rows) {
        const uint4* x[2 * M];
        uint4 next[2 * M];
#pragma unroll
        for (int i = 0; i < 2 * M; ++i) {
          x[i] = a + i64(row[i]) * (K / 16) + from / 16 + t;
          next[i] = x[i][0];
        }
        for (int k = 0; k < WORDS; k += 4) {
          uint4 now[2 * M];
#pragma unroll
          for (int i = 0; i < 2 * M; ++i) {
            now[i] = next[i];
            next[i] = x[i][min(k + 4, WORDS - 4)];  // on its way while this part is multiplied
          }
#pragma unroll
          for (int n = 0; n < GROUPS; ++n) {
            const uint4 w = w8[(8 * n + g) * WORDS + k + t];
#pragma unroll
            for (int i = 0; i < M; ++i) {
              MMA("s8", acc[n][i], now[2 * i].x, now[2 * i + 1].x, now[2 * i].y, now[2 * i + 1].y, w.x, w.y);
              MMA("s8", acc[n][i], now[2 * i].z, now[2 * i + 1].z, now[2 * i].w, now[2 * i + 1].w, w.z, w.w);
            }
          }
        }
      }
      if (K > COLS) __syncthreads();
    }
    float s[2 * M];
#pragma unroll
    for (int i = 0; i < 2 * M; ++i) s[i] = a_scale[row[i]] * m.step;
#pragma unroll
    for (int n = 0; n < OUT / 8; ++n) {
      const int col = slice * OUT + 8 * n + 2 * t;
      const float s0 = m.scale[col], s1 = m.scale[col + 1];
      float u0, u1;
      if (GATED) u0 = m.scale[FF + col], u1 = m.scale[FF + col + 1];
#pragma unroll
      for (int i = 0; i < 2 * M; ++i) {
        const int* v = acc[n][i / 2] + i % 2 * 2;
        float y0 = times(v[0], s0 * s[i]), y1 = times(v[1], s1 * s[i]);
        if (GATED) {
          const int* u = acc[n + OUT / 8][i / 2] + i % 2 * 2;
          y0 = swiglu7(y0, times(u[0], u0 * s[i]));
          y1 = swiglu7(y1, times(u[1], u1 * s[i]));
        }
        if (at + 8 * i + g < job.rows) out[i64(row[i]) * (WIDE / 2) + col / 2] = pair(y0, y1);
      }
    }
    if (K > COLS) return;
  }
}

// ---- Attention ----
// Queries, keys and values are INT8; the keys had their mean taken off and come in tiles of T. The probabilities are rounded to 8 bits
// per query and tile, against the tile's largest one. Sparse (arXiv 2612.08952): for every GROUP queries of a head each tile also exists
// as one virtual key and value, and only tiles with more than a given share of a query's attention are computed key by key.

constexpr int T = 64, KEYS = T * HEAD / 16;  // uint4s in a tile of INT8 keys or values
constexpr int WARPS = 8, TEAM = WARPS * 16;  // queries of a block
constexpr int ZERO = 0x4B400000;             // an integer added to these bits is the float ZERO_F + integer
constexpr float ZERO_F = 12582912.0f;

template <class V>
__device__ __forceinline__ V row_max(V v) {  // over the 4 threads with a row
  v = max(v, __shfl_xor_sync(ALL, v, 1));
  return max(v, __shfl_xor_sync(ALL, v, 2));
}
__device__ __forceinline__ float row_sum(float v) {
  v += __shfl_xor_sync(ALL, v, 1);
  return v + __shfl_xor_sync(ALL, v, 2);
}

// A block's TEAM queries of a head while they attend to one tile after the other. A warp has 16 rows, a thread parts of rows g and g + 8.
struct Team {
  static constexpr int THREADS = WARPS * 32, PART = 2 * KEYS / THREADS;  // a thread's share of a tile
  const int g = threadIdx.x % 32 / 4, t = threadIdx.x % 4;
  uint4 *shared, *p8;  // two tiles of keys and values, then every warp's [16 rows, T keys] of probabilities
  int h, kv, first, row[2];
  uint4 q[2][2];           // in the order of the tensor cores
  float unit[2], shift[2];  // log2 of weight: of an INT8 step of q, and what taking the mean off the keys took off
  float sum[2], o[HEAD / 8][4];
  int s[T / 8][4];  // rows g, g, g + 8, g + 8 with keys 8 j + 2 t, 8 j + 2 t + 1, alike
  uint4 coming[PART];
  int turn = 0;  // the tile in shared memory that is computed

  __device__ __forceinline__ Team(uint4* shared, const uint4* q8, const float* q_scale, const float* mean, int rows)
      : shared(shared), p8(shared + 4 * KEYS + threadIdx.x / 32 * T) {
    const int teams = (rows + TEAM - 1) / TEAM;
    h = blockIdx.x / teams, kv = h / (Q_HEADS / KV_HEADS), first = (blockIdx.x % teams * WARPS + threadIdx.x / 32) * 16;
    uint4* turned = shared + threadIdx.x * 4;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      row[r] = min(first + g + 8 * r, rows - 1);
      const uint4* mine = q8 + (i64(h) * rows + row[r]) * (HEAD / 16);
      unit[r] = q_scale[i64(h) * rows + row[r]] * (1.4426950408889634f / 11.313708498984761f);  // log2(e) / sqrt(HEAD)
      float s = 0;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const uint4 w = mine[4 * i + t];
        const u32 part[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int j = 0; j < 16; ++j) s += float(int(part[j / 4] << 24 - j % 4 * 8) >> 24) * mean[kv * HEAD + i * 64 + j / 4 * 16 + t * 4 + j % 4];
#pragma unroll
        for (int j = 0; j < 4; ++j) reinterpret_cast<u32*>(turned + 2 * i + j / 2)[j % 2 * 2 + r] = part[j];
      }
      shift[r] = row_sum(s) * unit[r];
      sum[r] = 0;
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 4; ++i) q[i / 2][i % 2] = turned[i];
#pragma unroll
    for (int i = 0; i < HEAD / 2; ++i) o[i / 4][i % 4] = 0;
    __syncthreads();
  }
  __device__ __forceinline__ void fetch(const uint4* k, const uint4* v, int tile) {
#pragma unroll
    for (int i = 0; i < PART; ++i) coming[i] = (i < PART / 2 ? k : v - KEYS)[i64(tile) * KEYS + i * THREADS + threadIdx.x];
  }
  __device__ __forceinline__ void keep() {
    turn ^= 1;
#pragma unroll
    for (int i = 0; i < PART; ++i) shared[turn * 2 * KEYS + i * THREADS + threadIdx.x] = coming[i];
    __syncthreads();
  }
  __device__ __forceinline__ void multiply() {  // s = ZERO + q @ k
    const uint4* k = shared + turn * 2 * KEYS + threadIdx.x % 32;
#pragma unroll
    for (int j = 0; j < T / 8; ++j) {
      s[j][0] = s[j][1] = s[j][2] = s[j][3] = ZERO;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const uint4 b = k[(2 * j + i) * 32];
        MMA("s8", s[j], q[i][0].x, q[i][0].y, q[i][0].z, q[i][0].w, b.x, b.y);
        MMA("s8", s[j], q[i][1].x, q[i][1].y, q[i][1].z, q[i][1].w, b.z, b.w);
      }
    }
  }
  template <class F>
  __device__ __forceinline__ void weigh(F weight) {  // weight(j, i), at most 1, of s[j][i]
#pragma unroll
    for (int j = 0; j < T / 8; ++j)
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const u32 x = whole(weight(j, 2 * r) * 255.0f), y = whole(weight(j, 2 * r + 1) * 255.0f);
        // threads that store together do not meet in a memory bank
        reinterpret_cast<u16*>(p8 + j / 4 * 32 + (j % 2 * 2 + t / 2) * 8 + g)[(j / 2 % 2 * 2 + r) * 2 + t % 2] = x & 0xFF | (y & 0xFF) << 8;
      }
  }
  // o += weights @ v * peak, sum alike; real: keys of the tile, others only fill it up
  __device__ __forceinline__ void take(const float* peak, int real) {
    __syncwarp();
    const uint4 p[2] = {p8[8 * t + g], p8[32 + 8 * t + g]};
    __syncwarp();
    auto times_p = [&](int* y, uint4 b) {
      MMA("u8", y, p[0].x, p[0].y, p[0].z, p[0].w, b.x, b.y);
      MMA("u8", y, p[1].x, p[1].y, p[1].z, p[1].w, b.z, b.w);
    };
    int n[4] = {};
    real -= 4 * t;
    auto ones = [&](int from) { return real >= from + 4 ? 0x01010101u : real <= from ? 0u : 0x01010101u >> (from + 4 - real) * 8; };
    times_p(n, make_uint4(ones(0), ones(16), ones(32), ones(48)));
    sum[0] += float(n[0]) * peak[0];
    sum[1] += float(n[2]) * peak[1];
    const uint4* v = shared + (turn * 2 + 1) * KEYS + threadIdx.x % 32;
#pragma unroll
    for (int j = 0; j < HEAD / 8; ++j) {
      int y[4] = {};
      times_p(y, v[j * 32]);
#pragma unroll
      for (int i = 0; i < 4; ++i) o[j][i] += float(y[i]) * peak[i / 2];
    }
  }
};

extern "C" {

// x [tokens, HEADS, D] bf16, signs [HEADS, D / 32] -> a INT8 of the same shape, scale [tokens, HEADS]
__global__ void rotate(const u32* x, const u32* signs, u32* a, float* scale, int tokens) {
  const int h = threadIdx.x / 32;
  const i64 i = i64(blockIdx.x) * HEADS + h;
  rotate_row<D, D, true>(x + i * (D / 2), signs + h * (D / 32), a + (i + i64(blockIdx.x) * HEADS) * (D / 4), scale + i, 1.0f);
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
#pragma unroll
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
    const i64 at = (i64(h) * tokens + first + r) * TOPK;
#pragma unroll
    for (int k = 0; k < TOPK; ++k)
      if (lane == k) ids[at + k] = id[k], prob[at + k] = best[k] * (5.16f / fmaxf(total, 1e-12f));
  }
}

// ids -> how many rows each expert has: counts [HEADS, EXPERTS], zero before
__global__ void count(const int* ids, int* counts, int tokens) {
  const i64 i = i64(blockIdx.x) * blockDim.x + threadIdx.x, rows = i64(tokens) * TOPK;
  if (i < HEADS * rows) atomicAdd(counts + i / rows * EXPERTS + ids[i], 1);
}

// counts -> plan [HEADS, `size`], zero before: the EXPERTS shares, largest first, then the same in jobs of at most ROUND rows;
// counts become the first row of each expert
__global__ void plan(int* counts, Share* plan, int tokens, int size) {
  int* mine = counts + blockIdx.x * EXPERTS;
  const int e = threadIdx.x, rows = mine[e];
  int first = 0, rank = 0, job = EXPERTS;
  for (int i = 0; i < EXPERTS; ++i) {
    const int n = mine[i];
    if (i < e) first += n;
    if (n > rows || (n == rows && i < e)) ++rank, job += (n + ROUND - 1) / ROUND;
  }
  __syncthreads();
  plan += blockIdx.x * size;
  plan[rank] = {e, first, rows};
  for (int at = 0; at < rows; at += ROUND) plan[job++] = {e, first + at, min(ROUND, rows - at)};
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
  sorted[i64(i) * (D / 16) + lane] = a[t * 2 * HEADS * (D / 16) + lane];
  if (lane == 0) sorted_scale[i] = scale[t * HEADS];
}

// a [rows, D] INT8, scale [rows] -> hidden [rows, FF] bf16
__global__ __launch_bounds__(128, 3) void gemm13(const Matrix* bank, const Share* plan, const uint4* a, const float* scale, u32* hidden) {
  gemm<128, D, 2, true>(bank, plan, a, scale, hidden);
}

// hidden, signs [FF / 32], prob [rows] -> a INT8 [rows, FF], scale [rows] times the routing weight
__global__ void rotate2(const u32* hidden, const u32* signs, const float* prob, u32* a, float* scale, int rows) {
  const i64 i = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (i < rows) rotate_row<FF, 1024, false>(hidden + i * (FF / 2), signs, a + i * (FF / 4), scale + i, prob[i]);
}

// a [rows, FF] INT8, scale [rows] -> y [rows, D] bf16
__global__ __launch_bounds__(256, 2) void gemm2(const Matrix* bank, const Share* plan, const uint4* a, const float* scale, u32* y) {
  gemm<256, FF, 2, false>(bank, plan + EXPERTS, a, scale, y);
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
  constexpr int N = 4, ALL_C = STREAMS * C, PART = 256;  // a warp takes N tokens; PART columns of proj are in shared memory at once
  extern __shared__ float4 part[];                         // [PART, 6], a column from each of the block's threads
  const int lane = threadIdx.x % 32, first = (blockIdx.x * (PART / 32) + threadIdx.x / 32) * N;
  const u32* mine[N];
  float h[N][24] = {}, power[N] = {};
#pragma unroll
  for (int r = 0; r < N; ++r) mine[r] = s + i64(min(first + r, tokens - 1)) * (ALL_C / 2);
  for (int from = 0; from < ALL_C; from += PART) {
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 6; ++j) part[threadIdx.x * 6 + j] = proj[(from + threadIdx.x) * 8 + j];
    __syncthreads();
    for (int c = lane; c < PART; c += 32) {
      float w[24];
#pragma unroll
      for (int j = 0; j < 6; ++j) {
        const float4 v = part[c * 6 + j];
        w[4 * j] = v.x, w[4 * j + 1] = v.y, w[4 * j + 2] = v.z, w[4 * j + 3] = v.w;
      }
#pragma unroll
      for (int r = 0; r < N; ++r) {
        const u32 two = mine[r][(from + c) / 2];
        const float v = c % 2 ? high(two) : low(two);
        power[r] += v * v;
#pragma unroll
        for (int j = 0; j < 24; ++j) h[r][j] += w[j] * v;
      }
    }
  }
#pragma unroll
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
// 96 channels, INT8 [Q_HEADS, tokens, HEAD] and scale [Q_HEADS, tokens]
__global__ void queries(const u32* q, const float* w, const float* rope, u32* q8, float* scale, int tokens) {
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
  const i64 row = h * tokens + i;
  q8[row * (HEAD / 4) + place_of(lane)] =
      whole(v[0] * mul) & 0xFF | (whole(v[1] * mul) & 0xFF) << 8 | (whole(v[2] * mul) & 0xFF) << 16 | whole(v[3] * mul) << 24;
  if (lane == 0) scale[row] = top / 127.0f;
}

// The virtual keys and values. queries [KV_HEADS, n, HEAD] fp16: the mean ones; k, v [KV_HEADS, tiles * T, HEAD] fp16, v in steps of its
// INT8 form -> k8 and v8 [KV_HEADS, n, tiles of virtual keys] as attend() wants them, and for every virtual key its scale and
// log2 of the weight that its product lacks. A block makes those of 4 tiles for 32 queries.
__global__ __launch_bounds__(64, 4) void glance(const u32* queries, const uint4* k, const uint4* v, u16* k8, u32* v8, float2* add, int tiles, int n) {
  constexpr int SIZE = 2 * KEYS;  // uint4s in a tile of fp16
  extern __shared__ uint4 shared[];
  const int g = threadIdx.x % 32 / 4, t = threadIdx.x % 4, fours = (tiles + T - 1) / T * (T / 4), sets = (n + 31) / 32;
  const int four = blockIdx.x % fours, set = blockIdx.x / fours % sets, first = (set * 2 + threadIdx.x / 32) * 16 + g;
  const i64 kv = blockIdx.x / fours / sets;
  auto place = [&](int r) { return (kv * n + first + 8 * r) * (fours / (T / 4)) + four / (T / 4); };  // of the tile of virtual keys
  u32 q[HEAD / 16][4], values[HEAD / 8][4] = {};
#pragma unroll
  for (int c = 0; c < HEAD / 16; ++c)
#pragma unroll
    for (int i = 0; i < 4; ++i) q[c][i] = queries[(kv * n + min(first + i % 2 * 8, n - 1)) * (HEAD / 2) + 8 * c + t + i / 2 * 4];
  for (int i = 0; i < 4; ++i) {
    const int tile = four * 4 + i;
    if (tile >= tiles) {
      if (t == 0)
        for (int r = 0; r < 2; ++r)
          if (first + 8 * r < n) add[place(r) * T + tile % T] = make_float2(0.0f, -1e30f);
      continue;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < SIZE / 64; ++j) {
      shared[j * 64 + threadIdx.x] = k[(kv * tiles + tile) * SIZE + j * 64 + threadIdx.x];
      shared[SIZE + j * 64 + threadIdx.x] = v[(kv * tiles + tile) * SIZE + j * 64 + threadIdx.x];
    }
    __syncthreads();
    float p[T / 8][4] = {}, top[2] = {-1e30f, -1e30f}, sum[2] = {}, lacks[2] = {};
#pragma unroll
    for (int j = 0; j < T / 8; ++j) {
      const u32* x = reinterpret_cast<const u32*>(shared) + (8 * j + g) * (HEAD / 2) + t;
#pragma unroll
      for (int c = 0; c < HEAD / 16; ++c) HMMA(p[j], q[c], x[8 * c], x[8 * c + 4]);
#pragma unroll
      for (int l = 0; l < 4; ++l) top[l / 2] = fmaxf(top[l / 2], p[j][l] *= 1.4426950408889634f / 11.313708498984761f);
    }
    top[0] = row_max(top[0]);
    top[1] = row_max(top[1]);
    u32 w[T / 16][4];
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
#pragma unroll
      for (int j = 0; j < T / 8; ++j)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const float x = exp2f(p[j][2 * r] - top[r]), y = exp2f(p[j][2 * r + 1] - top[r]);
          if (pass == 0) {
            sum[r] += x + y;
            lacks[r] -= x * p[j][2 * r] + y * p[j][2 * r + 1];
          } else {
            w[j / 2][j % 2 * 2 + r] = half(x * sum[r]) | half(y * sum[r]) << 16;
          }
        }
      if (pass == 0)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const float all = row_sum(sum[r]);
          sum[r] = 1.0f / all;
          lacks[r] = log2f(all) + top[r] + row_sum(lacks[r]) * sum[r];
        }
    }
    auto mix = [&](const uint4* from, float(*o)[4]) {
#pragma unroll
      for (int u = 0; u < HEAD / 8; ++u) {
        o[u][0] = o[u][1] = o[u][2] = o[u][3] = 0;
        const u16* x = reinterpret_cast<const u16*>(from) + 8 * u + g;
#pragma unroll
        for (int m = 0; m < T / 16; ++m) {
          auto keys = [&](int key) { return u32(x[key * HEAD]) | u32(x[(key + 1) * HEAD]) << 16; };
          HMMA(o[u], w[m], keys(16 * m + 2 * t), keys(16 * m + 2 * t + 8));
        }
      }
    };
    float o[HEAD / 8][4];
    mix(shared, o);
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      float most = 1e-8f;
#pragma unroll
      for (int u = 0; u < HEAD / 8; ++u) most = fmaxf(most, fmaxf(fabsf(o[u][2 * r]), fabsf(o[u][2 * r + 1])));
      most = row_max(most);
      if (first + 8 * r >= n) continue;
      if (t == 0) add[place(r) * T + tile % T] = make_float2(most / 127.0f, lacks[r]);
#pragma unroll
      for (int u = 0; u < HEAD / 8; ++u) {
        const int c = 8 * u + 2 * t, key = tile % T;
        k8[place(r) * (T * HEAD / 2) + ((key / 8 * 2 + c / 64) * 8 + key % 8) * 32 + c / 4 % 4 * 8 + c / 16 % 4 * 2 + c / 2 % 2] =
            whole(o[u][2 * r] * (127.0f / most)) & 0xFF | (whole(o[u][2 * r + 1] * (127.0f / most)) & 0xFF) << 8;
      }
    }
    mix(shared + SIZE, o);
#pragma unroll
    for (int u = 0; u < HEAD / 2; ++u) values[u / 4][u % 4] |= (whole(o[u / 4][u % 4]) & 0xFF) << 8 * i;
  }
#pragma unroll
  for (int u = 0; u < HEAD / 2; ++u)
    if (first + u % 4 / 2 * 8 < n)
      v8[place(u % 4 / 2) * (T * HEAD / 4) + (u / 4 * 8 + 2 * t + u % 2) * 16 + four % 4 * 4 + four % 16 / 4] = values[u / 4][u % 4];
}

// The tiles that count by their virtual keys. q8 [Q_HEADS, rows, HEAD], q_scale [Q_HEADS, rows]; mean [KV_HEADS, HEAD]; k8, v8 and add
// from glance(); sinks [Q_HEADS]: logit of the key that each head can look at instead. Of the first `fixed` of `tiles` those with less than
// `share` millionths of each row's attention -> wanted [Q_HEADS, teams, 2 * tiles of virtual keys]: a bit for each of the other tiles;
// sum [Q_HEADS, rows] of the weights, out [Q_HEADS, rows, HEAD], both for weights up to 255
__global__ __launch_bounds__(256, 2) void far(const uint4* q8, const float* q_scale, const float* mean, const uint4* k8, const uint4* v8,
                           const float2* add, const float* sinks, u32* wanted, float* sum, float* out, int tiles, int fixed, int share, int rows) {
  extern __shared__ uint4 shared[];
  Team a(shared, q8, q_scale, mean, rows);
  const int far_tiles = (tiles + T - 1) / T, t = a.t;
  const i64 set = i64(a.h) * ((rows + GROUP - 1) / GROUP) + a.first / GROUP;
  u32* bits = reinterpret_cast<u32*>(shared + 4 * KEYS + WARPS * T);
  k8 += set * far_tiles * KEYS;
  v8 += set * far_tiles * KEYS;
  add += set * far_tiles * T;
  wanted += i64(blockIdx.x) * far_tiles * 2;
  float limit[2] = {};
  for (int i = 0; i < 2 * far_tiles; ++i) {  // all to get the limit, and again
    const int tile = i % far_tiles;
    if (threadIdx.x < 2) {
      const int from = (tile * 2 + threadIdx.x) * 32;
      const u32 always = from >= fixed ? ALL : from + 32 > fixed ? ALL << fixed - from : 0;
      bits[i % 2 * 2 + threadIdx.x] = from >= tiles ? 0 : from + 32 > tiles ? always & ALL >> from + 32 - tiles : always;
    }
    a.fetch(k8, v8, tile);
    a.keep();
    a.multiply();
    float2 key[T / 8][2];
#pragma unroll
    for (int j = 0; j < T / 4; ++j) key[j / 2][j % 2] = add[tile * T + j / 2 * 8 + 2 * t + j % 2];
    auto logit = [&](int j, int i) { return (__int_as_float(a.s[j][i]) - ZERO_F) * (a.unit[i / 2] * key[j][i % 2].x) + key[j][i % 2].y; };
    float top[2] = {-1e30f, -1e30f}, all[2] = {};
    u32 hit[2] = {};
#pragma unroll
    for (int j = 0; j < T / 8; ++j)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float w = exp2f(logit(j, i) + a.shift[i / 2]);
        all[i / 2] += w;
        if (w > limit[i / 2]) hit[j / 4] |= 1u << j % 4 * 8 + 2 * t + i % 2;
      }
    if (i < far_tiles) {
#pragma unroll
      for (int r = 0; r < 2; ++r) a.sum[r] += row_sum(all[r]);
      if (i == far_tiles - 1)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          limit[r] = (a.sum[r] + expf(sinks[a.h])) * share * 1e-6f;
          a.sum[r] = 0;
        }
      continue;
    }
    u32* now = bits + i % 2 * 2;
#pragma unroll
    for (int x = 0; x < 2; ++x) {
#pragma unroll
      for (int d = 1; d < 32; d *= 2) hit[x] |= __shfl_xor_sync(ALL, hit[x], d);
      if (threadIdx.x % 32 == 0) atomicOr(now + x, hit[x]);
    }
    __syncthreads();
#pragma unroll
    for (int x = 0; x < 2; ++x) {
      hit[x] = now[x];
      if (threadIdx.x == x) wanted[tile * 2 + x] = hit[x];
    }
#pragma unroll
    for (int j = 0; j < T / 2; ++j) top[j % 4 / 2] = fmaxf(top[j % 4 / 2], logit(j / 4, j % 4));
    top[0] = row_max(top[0]);
    top[1] = row_max(top[1]);
    a.weigh([&](int j, int i) { return hit[j / 4] >> j % 4 * 8 + 2 * t + i % 2 & 1 ? 0.0f : exp2f(logit(j, i) - top[i / 2]); });
    const float peak[2] = {exp2f(top[0] + a.shift[0]), exp2f(top[1] + a.shift[1])};
    a.take(peak, T);
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    if (a.first + a.g + 8 * r >= rows) continue;
    const i64 at = i64(a.h) * rows + a.row[r];
    if (t == 0) sum[at] = a.sum[r];
#pragma unroll
    for (int j = 0; j < HEAD / 8; ++j)
      reinterpret_cast<float2*>(out)[at * (HEAD / 2) + 4 * j + t] = make_float2(a.o[j][2 * r], a.o[j][2 * r + 1]);
  }
}

// The tiles that are computed key by key: all, or those wanted, and then what far() made is added. q8, q_scale, mean, sinks: see far();
// k8 [KV_HEADS, tiles * T, HEAD], k_scale [KV_HEADS, tiles]; v8 [KV_HEADS, tiles, HEAD, T keys], v_scale [KV_HEADS, HEAD];
// gate [rows, Q_HEADS] -> out [rows, Q_HEADS, HEAD] bf16
__global__ __launch_bounds__(256, 2) void attend(const uint4* q8, const float* q_scale, const float* mean, const uint4* k8, const float* k_scale,
                              const uint4* v8, const float* v_scale, const float* sinks, const float* gate, const u32* wanted,
                              const float* far_sum, const float* far_out, u32* out, int tokens, int rows) {
  extern __shared__ uint4 shared[];
  Team a(shared, q8, q_scale, mean, rows);
  const int tiles = (tokens + T - 1) / T, t = a.t;
  k8 += i64(a.kv) * tiles * KEYS;
  v8 += i64(a.kv) * tiles * KEYS;
  k_scale += a.kv * tiles;
  if (wanted) {
    wanted += i64(blockIdx.x) * ((tiles + T - 1) / T) * 2;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const i64 at = i64(a.h) * rows + a.row[r];
      a.sum[r] = far_sum[at];
#pragma unroll
      for (int j = 0; j < HEAD / 8; ++j) {
        const float2 o = reinterpret_cast<const float2*>(far_out)[at * (HEAD / 2) + 4 * j + t];
        a.o[j][2 * r] = o.x;
        a.o[j][2 * r + 1] = o.y;
      }
    }
  }
  int word = -1;
  u32 bits = 0;
  auto next = [&](int tile) {  // the tile to compute after this one
    if (!wanted) return tile + 1;
    while (!bits) {
      if (++word * 32 >= tiles) return tiles;
      bits = wanted[word];
    }
    tile = word * 32 + __ffs(bits) - 1;
    bits &= bits - 1;
    return tile;
  };
  int tile = next(-1);
  a.fetch(k8, v8, min(tile, tiles - 1));
  a.keep();
  while (tile < tiles) {
    a.multiply();
    float peak[2], x[2], y[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      int top = 0;
#pragma unroll
      for (int j = 0; j < T / 8; ++j) top = max(top, max(a.s[j][2 * r], a.s[j][2 * r + 1]));
      top = row_max(top);
      x[r] = a.unit[r] * k_scale[tile];
      y[r] = -__int_as_float(top) * x[r];
      peak[r] = exp2f((__int_as_float(top) - ZERO_F) * x[r] + a.shift[r]);
    }
    a.weigh([&](int j, int i) { return exp2f(__int_as_float(a.s[j][i]) * x[i / 2] + y[i / 2]); });
    const int ahead = next(tile);
    a.fetch(k8, v8, min(ahead, tiles - 1));  // on its way while this tile is computed
    a.take(peak, tokens - tile * T);
    a.keep();
    tile = ahead;
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    if (a.first + a.g + 8 * r >= rows) continue;
    const float f = gate[i64(a.row[r]) * Q_HEADS + a.h] / (a.sum[r] + 255.0f * expf(sinks[a.h]));
#pragma unroll
    for (int j = 0; j < HEAD / 8; ++j) {
      const int c = 8 * j + 2 * t;
      out[(i64(a.row[r]) * Q_HEADS + a.h) * (HEAD / 2) + c / 2] =
          pair(a.o[j][2 * r] * f * v_scale[a.kv * HEAD + c], a.o[j][2 * r + 1] * f * v_scale[a.kv * HEAD + c + 1]);
    }
  }
}
}
