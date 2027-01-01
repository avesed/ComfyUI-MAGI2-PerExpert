// The residual mixes by the CPU (AVX2), for streams that stay in RAM: the card sends only a branch's output and gets the next one's input.
// The same as magi2_mix_out and magi2_mix_in in experts.cpp. Built by build.sh.
#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#define AVX2 __attribute__((target("avx2,fma"), always_inline)) inline

namespace {
constexpr int STREAMS = 4, C = 6144, SUMS = 24;
constexpr int RUN = 128, AHEAD = 256;  // columns at once, and on their way from RAM
constexpr int N = 12;                  // tokens at once: their sums and two operands fill the 16 registers

AVX2 __m256 load(const uint16_t* x) { return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x))), 16)); }
AVX2 __m256i nearest(__m256 v) {
  const __m256i u = _mm256_castps_si256(v), odd = _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1));
  return _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(u, _mm256_set1_epi32(0x7FFF)), odd), 16);
}
AVX2 void store(uint16_t* x, __m256 v, __m256 w) {
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(x), _mm256_permute4x64_epi64(_mm256_packus_epi32(nearest(v), nearest(w)), 0xD8));
}
AVX2 float total(__m256 v) {
  const __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)), b = _mm_add_ps(a, _mm_movehl_ps(a, a));
  return _mm_cvtss_f32(_mm_add_ss(b, _mm_movehdup_ps(b)));
}

// A 4 x 4 matrix made doubly stochastic by 20 rounds of Sinkhorn-Knopp, from a softmax of each row
AVX2 void balance(const float* logits, float* out) {
  __m128 m[4];
  for (int i = 0; i < 4; ++i) {
    const float* l = logits + 4 * i;
    const float top = std::max(std::max(l[0], l[1]), std::max(l[2], l[3]));
    m[i] = _mm_setr_ps(std::exp(l[0] - top), std::exp(l[1] - top), std::exp(l[2] - top), std::exp(l[3] - top));
  }
  const __m128 one = _mm_set1_ps(1);
  auto sums = [&]() __attribute__((target("avx2,fma"))) { return _mm_add_ps(_mm_add_ps(m[0], m[1]), _mm_add_ps(m[2], m[3])); };
  _MM_TRANSPOSE4_PS(m[0], m[1], m[2], m[3]);  // columns of the matrix from here on
  __m128 s = _mm_div_ps(one, sums());
  for (auto& x : m) x = _mm_add_ps(_mm_mul_ps(x, s), _mm_set1_ps(1e-12f));
  for (int i = 0; i < 40; ++i) {  // columns and rows in turn
    _MM_TRANSPOSE4_PS(m[0], m[1], m[2], m[3]);
    s = _mm_div_ps(one, sums());
    for (auto& x : m) x = _mm_mul_ps(x, s);
  }
  _MM_TRANSPOSE4_PS(m[0], m[1], m[2], m[3]);
  for (int i = 0; i < 4; ++i) _mm_storeu_ps(out + 4 * i, m[i]);
}
}  // namespace

// from [tokens, STREAMS, C] bf16 mixed by gates [tokens, 32], with the branch's output y [tokens, C] bf16 -> to, like from; then gates and
// x, like y, become those of the next branch, by proj [STREAMS * C, 32] and bias [32] (24 used), unless proj is null. change, like from: with add it
// is added to the streams, else it becomes what they have more than it. to null: the mixed streams are not written, which spares RAM its
// traffic; gates go to late_gates, and the next call makes up for it with this y as late
extern "C" __attribute__((target("avx2,fma"))) void magi2_mix_cpu(const uint16_t* from, uint16_t* to, uint16_t* change, int add, const uint16_t* y, float* gates,
                                                                  const uint16_t* late, float* late_gates, uint16_t* x, const float* proj, const float* bias,
                                                                  int tokens) {
  constexpr size_t ALL = STREAMS * C;
  for (int t = 0; t < tokens; t += N) {
    const int rows = std::min(N, tokens - t);
    alignas(32) float v[N][STREAMS][RUN], sum[N][SUMS] = {}, power[N] = {};
    float of[N][STREAMS][STREAMS + 2] = {};  // what a mixed stream takes of the streams, of y and of late
    for (int r = 0; r < rows; ++r) {
      const float *gate = gates + size_t(t + r) * 32, *before = late_gates + size_t(t + r) * 32;
      for (int n = 0; n < STREAMS; ++n) {
        const float* g = gate + 8 + 4 * n;
        of[r][n][STREAMS] = gate[4 + n];
        for (int m = 0; m < STREAMS; ++m) {
          if (!late) of[r][n][m] = g[m];
          for (int k = 0; late && k < STREAMS; ++k) of[r][n][m] += g[k] * before[8 + 4 * k + m];
          if (late) of[r][n][STREAMS + 1] += g[m] * before[4 + m];
        }
      }
      if (!to) std::copy_n(gate, 32, late_gates + size_t(t + r) * 32);
    }
    for (int c = 0; c < C; c += RUN) {
      for (int r = 0; r < rows; ++r) {
        const size_t at = (t + r) * ALL + c, in = size_t(t + r) * C + c;
        __m256 p = _mm256_setzero_ps();
        for (int i = 0; i < RUN; i += 32)
          for (int m = 0; m < STREAMS; ++m) _mm_prefetch(reinterpret_cast<const char*>(from + at + m * C + AHEAD + i), _MM_HINT_T0);
        for (int i = 0; i < RUN; i += 16) {
          __m256 s[STREAMS + 2][2], z[STREAMS][2];
          for (int k = 0; k < 2; ++k) {
            s[STREAMS][k] = load(y + in + i + 8 * k);
            if (late) s[STREAMS + 1][k] = load(late + in + i + 8 * k);
            for (int m = 0; m < STREAMS; ++m) s[m][k] = load(from + at + m * C + i + 8 * k);
          }
          for (int n = 0; n < STREAMS; ++n) {
            for (int k = 0; k < 2; ++k) {
              __m256 w = _mm256_mul_ps(s[0][k], _mm256_broadcast_ss(of[r][n]));
              for (int m = 1; m <= STREAMS; ++m) w = _mm256_fmadd_ps(s[m][k], _mm256_broadcast_ss(of[r][n] + m), w);
              if (late) w = _mm256_fmadd_ps(s[STREAMS + 1][k], _mm256_broadcast_ss(of[r][n] + STREAMS + 1), w);
              if (change && add) w = _mm256_add_ps(w, load(change + at + n * C + i + 8 * k));
              p = _mm256_fmadd_ps(w, w, p);
              _mm256_store_ps(v[r][n] + i + 8 * k, z[n][k] = w);
            }
            if (change && !add) {
              uint16_t* d = change + at + n * C + i;
              store(d, _mm256_sub_ps(z[n][0], load(d)), _mm256_sub_ps(z[n][1], load(d + 8)));
            }
            if (to) store(to + at + n * C + i, z[n][0], z[n][1]);
          }
        }
        power[r] += total(p);
      }
      if (!proj) continue;
      for (int n = 0; n < STREAMS; ++n) {
        for (int k = 0; k < SUMS; k += 8) {
          const float* w = proj + (size_t(n) * C + c) * 32 + k;
          __m256 h[N];
          for (int r = 0; r < N; ++r) h[r] = _mm256_load_ps(sum[r] + k);
          for (int i = 0; i < RUN; ++i, w += 32) {
            const __m256 part = _mm256_loadu_ps(w);
#pragma unroll
            for (int r = 0; r < N; ++r) h[r] = _mm256_fmadd_ps(_mm256_broadcast_ss(v[r][n] + i), part, h[r]);
          }
          for (int r = 0; r < N; ++r) _mm256_store_ps(sum[r] + k, h[r]);
        }
      }
    }
    if (!proj) continue;
    for (int r = 0; r < rows; ++r) {
      float* gate = gates + size_t(t + r) * 32;
      const float scale = 1 / std::sqrt(power[r] / ALL + 1e-6f);
      float logits[SUMS];
      for (int i = 0; i < SUMS; ++i) logits[i] = sum[r][i] * scale + bias[i];
      for (int i = 0; i < 8; ++i) gate[i] = (i < 4 ? 1 : 2) / (1 + std::exp(-logits[i]));
      balance(logits + 8, gate + 8);
      // the next input out of the streams as they are in RAM, and of y if they are not mixed there
      const uint16_t *s = (to ? to : from) + (t + r) * ALL, *in = y + size_t(t + r) * C;
      float part[STREAMS + 1] = {};
      for (int m = 0; m <= STREAMS; ++m)
        for (int n = 0; n < STREAMS; ++n) part[m] += gate[n] * (to ? n == m : of[r][n][m]);
      for (int c = 0; c < C; c += 16) {
        __m256 w[2];
        for (int k = 0; k < 2; ++k) {
          w[k] = _mm256_mul_ps(load(s + c + 8 * k), _mm256_broadcast_ss(part));
          for (int m = 1; m < STREAMS; ++m) w[k] = _mm256_fmadd_ps(load(s + m * C + c + 8 * k), _mm256_broadcast_ss(part + m), w[k]);
          if (!to) w[k] = _mm256_fmadd_ps(load(in + c + 8 * k), _mm256_broadcast_ss(part + STREAMS), w[k]);
        }
        store(x + size_t(t + r) * C + c, w[0], w[1]);
      }
    }
  }
}
