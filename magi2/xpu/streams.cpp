// The residual mixes by the CPU (AVX2), for streams that stay in RAM: the card sends only a branch's output and gets the next one's input.
// The same as magi2_mix_out and magi2_mix_in in experts.cpp. Built by build.sh.
#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#define AVX2 __attribute__((target("avx2,fma"), always_inline)) inline

namespace {
constexpr int STREAMS = 4, C = 6144, SUMS = 24, RUN = 128, N = 4;  // RUN: columns at once, N: tokens at once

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

// from [tokens, STREAMS, C] bf16 mixed by gates [tokens, 32], with the branch's output x [tokens, C] bf16 -> to, like from; then x and gates
// become those of the next branch, by proj [STREAMS * C, 32] and bias [32] (24 used), unless proj is null. change, like from: with add it
// is added to the streams, else it becomes what they have more than it
extern "C" __attribute__((target("avx2,fma"))) void magi2_mix_cpu(const uint16_t* from, uint16_t* to, uint16_t* change, int add, uint16_t* x, float* gates,
                                                                  const float* proj, const float* bias, int tokens) {
  constexpr size_t ALL = STREAMS * C;
  for (int t = 0; t < tokens; t += N) {
    const int rows = std::min(N, tokens - t);
    alignas(32) float v[N][STREAMS][RUN], sum[N][SUMS] = {}, power[N] = {};
    for (int c = 0; c < C; c += RUN) {
      for (int r = 0; r < rows; ++r) {
        const float* gate = gates + size_t(t + r) * 32;
        const size_t at = (t + r) * ALL + c;
        __m256 p = _mm256_setzero_ps();
        for (int i = 0; i < RUN; i += 16) {
          __m256 s[STREAMS][2], y[2], z[STREAMS][2];
          for (int k = 0; k < 2; ++k) {
            y[k] = load(x + size_t(t + r) * C + c + i + 8 * k);
            for (int m = 0; m < STREAMS; ++m) s[m][k] = load(from + at + m * C + i + 8 * k);
          }
          for (int n = 0; n < STREAMS; ++n) {
            for (int k = 0; k < 2; ++k) {
              __m256 w = _mm256_mul_ps(y[k], _mm256_broadcast_ss(gate + 4 + n));
              for (int m = 0; m < STREAMS; ++m) w = _mm256_fmadd_ps(s[m][k], _mm256_broadcast_ss(gate + 8 + 4 * n + m), w);
              if (change && add) w = _mm256_add_ps(w, load(change + at + n * C + i + 8 * k));
              p = _mm256_fmadd_ps(w, w, p);
              _mm256_store_ps(v[r][n] + i + 8 * k, z[n][k] = w);
            }
            if (change && !add) {
              uint16_t* d = change + at + n * C + i;
              store(d, _mm256_sub_ps(z[n][0], load(d)), _mm256_sub_ps(z[n][1], load(d + 8)));
            }
            store(to + at + n * C + i, z[n][0], z[n][1]);
          }
        }
        power[r] += total(p);
      }
      if (!proj) continue;
      for (int n = 0; n < STREAMS; ++n) {
        const float* w = proj + (size_t(n) * C + c) * 32;
        __m256 h[N][3];
        for (int r = 0; r < N; ++r)
          for (int k = 0; k < 3; ++k) h[r][k] = _mm256_load_ps(sum[r] + 8 * k);
        for (int i = 0; i < RUN; ++i, w += 32) {
          const __m256 w0 = _mm256_loadu_ps(w), w1 = _mm256_loadu_ps(w + 8), w2 = _mm256_loadu_ps(w + 16);
#pragma unroll
          for (int r = 0; r < N; ++r) {
            const __m256 a = _mm256_broadcast_ss(v[r][n] + i);
            h[r][0] = _mm256_fmadd_ps(a, w0, h[r][0]);
            h[r][1] = _mm256_fmadd_ps(a, w1, h[r][1]);
            h[r][2] = _mm256_fmadd_ps(a, w2, h[r][2]);
          }
        }
        for (int r = 0; r < N; ++r)
          for (int k = 0; k < 3; ++k) _mm256_store_ps(sum[r] + 8 * k, h[r][k]);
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
      const uint16_t* s = to + (t + r) * ALL;
      for (int c = 0; c < C; c += 16) {
        __m256 y[2];
        for (int k = 0; k < 2; ++k) {
          y[k] = _mm256_mul_ps(load(s + c + 8 * k), _mm256_broadcast_ss(gate));
          for (int n = 1; n < STREAMS; ++n) y[k] = _mm256_fmadd_ps(load(s + n * C + c + 8 * k), _mm256_broadcast_ss(gate + n), y[k]);
        }
        store(x + size_t(t + r) * C + c, y[0], y[1]);
      }
    }
  }
}
