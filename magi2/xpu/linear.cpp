// Linear layers in INT8 on Xe2 (Arc B580): inputs and weights get the same sign flips and Hadamard blocks, which cancel out in the product,
// and one scale per row. Built by build.sh.
#include "common.hpp"

constexpr auto S8 = xmx::dpas_argument_type::s8;
constexpr properties CACHED{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};
constexpr int ROT = 1024;  // channels that are turned together

extern "C" {
// x [n, K] bf16, signs [K / 32] -> out INT8 and scale [n]. tiled: as magi2_linear wants weights, [n / 16] [K / 32] [8 fours of channels] [16 rows]
void magi2_to_int8(sycl::queue* q, const bf16* x, const u32* signs, int8_t* out, float* scale, int n, int K, int tiled) {
  launch(q, n, 1, [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
    const size_t i = it.get_global_id(0);
    const simd<u32, 32> up(31, -1);
    float top = 1e-8f;
    for (int turn = 0; turn < 2; ++turn) {  // all for the largest value, and again
      for (int c = 0; c < K; c += ROT) {
        const simd<u32, 32> flip = block_load<u32, 32>(signs + c / 32, properties{alignment<4>});
        simd<float, 32> v[ROT / 32], most = 0;
        each<ROT / 32, 4>([&](auto j) {
          simd<u32, 64> four = block_load<u32, 64>(reinterpret_cast<const u32*>(x + i * K + c + 32 * j), properties{alignment<64>});
          each<4>([&](auto k) {
            simd<u32, 32> u = four.template bit_cast_view<uint16_t>().template select<32, 1>(32 * k);
            u = (u << 16) ^ ((simd<u32, 32>(u32(flip[j + k])) << up) & 0x80000000);
            v[j + k] = u.template bit_cast_view<float>();
          });
        });
        hadamard<0, ROT>(v);
        if (turn == 0) {
          each<ROT / 32>([&](auto j) { most = max(most, abs(v[j])); });
          top = std::max(top, hmax<float>(most));
          continue;
        }
        each<ROT / 32, 2>([&](auto j) {
          simd<int8_t, 64> y;
          each<2>([&](auto k) { y.template select<32, 1>(32 * k) = simd<int, 32>(rnde<float, 32>(simd<float, 32>(v[j + k] * (127.0f / top)))); });
          simd<u32, 16> fours = y.template bit_cast_view<u32>();
          if (tiled)
            scatter<u32, 16>(reinterpret_cast<u32*>(out + i / 16 * 16 * K + (c + 32 * j) * 16 + i % 16 * 4), simd<u32, 16>(0, 64), fours);
          else
            block_store<u32, 16>(reinterpret_cast<u32*>(out + i * K + c + 32 * j), fours, properties{alignment<64>});
        });
      }
    }
    block_store<float, 1>(scale + i, simd<float, 1>(top * (0.03125f / 127.0f)));  // 1 / sqrt(ROT)
  });
}

// x [rows, K] INT8 and its scale [rows], w [N, K] tiled INT8 and its scale [N] -> out [rows, N] bf16
void magi2_linear(sycl::queue* q, const int8_t* x, const float* x_scale, const int8_t* w, const float* w_scale, bf16* out, int rows, int K, int N) {
  constexpr int M = 32, WIDE = 64, TEAM = 32;  // rows and outputs of a thread; the threads of a group have DOWN row blocks side by side
  constexpr int DOWN = 8, ACROSS = TEAM / DOWN;
  const int down = (rows + M * DOWN - 1) / (M * DOWN), across = (N + WIDE * ACROSS - 1) / (WIDE * ACROSS);
  launch(q, size_t(down) * across, TEAM, [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
    const int group = it.get_group(0), me = it.get_local_id(0);
    const int first = (group / across * DOWN + me / ACROSS) * M, at = (group % across * ACROSS + me % ACROSS) * WIDE;
    if (first >= rows || at >= N) return;
    const int count = std::min(M, rows - first);
    const int8_t* mine = w + size_t(at) * K;
    simd<int, 128> sum[WIDE / 16][M / 8];  // [8 rows] [16 outputs] each
    each<WIDE / 16>([&](auto b) { each<M / 8>([&](auto m) { sum[b][m] = 0; }); });
    auto load = [=](int k) {  // two blocks of 32 channels, each [M, 8 dwords]
      return load_2d<u32, 8, M, 2>(reinterpret_cast<const u32*>(x), K - 1, first + count - 1, K - 1, k / 4, first, CACHED);
    };
    auto block = [=](int b, int k) { return reinterpret_cast<const uint64_t*>(mine + size_t(b) * 16 * K + k * 16); };
    simd<u32, 16 * M> v = load(0);
    for (int k = 0; k < K; k += 64) {
      simd<u32, 16 * M> next = load(std::min(k + 64, K - 64));  // on its way while v is multiplied
      if (k + 128 < K) each<WIDE / 16>([&](auto b) { each<2>([&](auto i) { prefetch<uint64_t, 64>(block(b, k + 128 + 32 * i), CACHED); }); });
      each<2>([&](auto i) {
        simd<uint64_t, 64> y[WIDE / 16];
        each<WIDE / 16>([&](auto b) { y[b] = block_load<uint64_t, 64>(block(b, k + 32 * i), CACHED); });
        each<WIDE / 16>([&](auto b) {
          each<M / 8>([&](auto m) {
            simd<u32, 64> z = v.template select<64, 1>(8 * M * i + 64 * m);
            sum[b][m] = xmx::dpas<8, 8, int, int, uint64_t, u32, S8, S8>(sum[b][m], y[b], z);
          });
        });
      });
      v = next;
    }
    const simd<float, M> sx = block_load<float, M>(x_scale + first, properties{alignment<4>});
    simd<float, WIDE> sw = block_load<float, WIDE>(w_scale + at, properties{alignment<4>});
    each<M / 8>([&](auto m) {
      each<WIDE, 32>([&](auto part) {
        simd<bf16, 8 * 32> y;
        each<8>([&](auto r) {
          simd<float, 32> z;
          each<2>([&](auto b) { z.template select<16, 1>(16 * b) = simd<int, 16>(sum[part / 16 + b][m].template select<16, 1>(16 * r)); });
          y.template select<32, 1>(32 * r) = simd<bf16, 32>(simd<float, 32>(z * sw.template select<32, 1>(part) * float(sx[8 * m + r])));
        });
        store_2d<u32, 16, 8>(reinterpret_cast<u32*>(out), 2 * N - 1, first + count - 1, 2 * N - 1, (at + part) / 2, first + 8 * m, y.template bit_cast_view<u32>().read());
      });
    });
  });
}
}
