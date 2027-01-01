// Attention on Xe2 (Arc B580) in explicit SIMD, with matrix instructions (XMX) in INT8 for queries x keys and weights x values. Sparse, if asked:
// keys come in blocks of 64, and for every group of 512 queries of a head each block also exists as one virtual key and value, made with
// the group's mean query (arXiv 2612.08952). A block that gets more than a given share of a query's attention is computed key by key,
// the others by their virtual key. Built by build.sh.
#include "common.hpp"

constexpr auto S8 = xmx::dpas_argument_type::s8, U8 = xmx::dpas_argument_type::u8;
constexpr int KV_HEADS = 8, HEAD = 128, PITCH = HEAD * 2 - 1;
constexpr int BLOCK = 64, GROUP = 512;
constexpr int SHARE = 32, CREW = 4;  // queries of a thread; threads whose queries want the same blocks
constexpr float SCALE = 0.08838834764831845f, LOG2E = 1.4426950408889634f;  // 1 / sqrt(HEAD)
constexpr int AHEAD = 2;  // parts of keys or values on their way while one is multiplied
constexpr u32 FLIPPED[HEAD / 32] = {0x9E3779B9, 0x7F4A7C15, 0xF39CC060, 0x5CEDC834};  // channels whose sign changes, at random
constexpr properties TILE{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>, alignment<64>};
constexpr properties CACHED{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};

// Of a block of INT8 keys or values the i-th part for a matrix instruction. Keys: [4 x 16 keys] [4 x 32 channels] parts of [8 fours of
// channels] [16 keys]; values: [8 x 16 channels] [2 x 32 keys] parts of [8 fours of keys] [16 channels]
ESIMD_INLINE simd<uint64_t, 64> tile(const int8_t* block, int i) {
  return block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(block) + i * 64, TILE);
}

// SHARE queries as INT8 for the matrix instructions: [SHARE] [32 channels] each, and a scale for each query
struct Rounded {
  simd<u32, 8 * SHARE> q[HEAD / 32];
  simd<float, SHARE> scale;
};

constexpr float ROUND = 12582912.0f;  // added to a float it leaves the nearest whole number in the lowest bits; a whole number below 2^22 added
                                      // to its bits is added to the float
// to = from + a b in INT8; the sums are whole numbers on top of ROUND. a has A precision
template <xmx::dpas_argument_type A, class B>
ESIMD_INLINE void add_product(simd<float, 128>& to, simd<float, 128>& from, B& b, simd<u32, 64> a) {
  simd<int, 128> sum = xmx::dpas<8, 8, int, int, typename B::element_type, u32, S8, A>(simd<int, 128>(from.template bit_cast_view<int>()), b, a);
  to = sum.template bit_cast_view<float>().read();
}

template <int N>
ESIMD_INLINE simd<uint8_t, N> low_bytes(simd<float, N> x) {
  return x.template bit_cast_view<uint8_t>().template select<N, 4>(0);
}

// use(i, load(i)) for i below N; what comes next is on its way meanwhile
template <int N, class L, class F>
ESIMD_INLINE void ahead(L load, F use) {
  decltype(load(0)) y[AHEAD + 1];
  each<AHEAD>([&](auto i) { y[i] = load(i); });
  each<N>([&](auto i) {
    if constexpr (i + AHEAD < N) y[(i + AHEAD) % (AHEAD + 1)] = load(i + AHEAD);
    use(i, y[i % (AHEAD + 1)]);
  });
}

// f over the 16 columns of each of 8 rows
template <class T, int N, class F>
ESIMD_INLINE simd<T, 8> fold(simd<T, N> x, F f) {
  if constexpr (N == 8) return x;
  else return fold(simd<T, N / 2>(f(simd<T, N / 2>(x.template select<N / 2, 2>(0)), simd<T, N / 2>(x.template select<N / 2, 2>(1)))), f);
}

// The queries from `row` on; along: their products with mean
ESIMD_INLINE void round(const bf16* queries, int rows, int row, simd<float, HEAD> mean, Rounded& x, simd<float, SHARE>& along) {
  each<SHARE / 8>([&](auto u) {
    simd<u32, 128> q[HEAD / 32];  // [8 rows] [32 channels] each
    each<HEAD / 32>([&](auto c) { q[c] = load_2d<u32, 16, 8>(reinterpret_cast<const u32*>(queries), PITCH, rows - 1, PITCH, c * 16, row + u * 8, CACHED); });
    each<8>([&](auto i) {
      simd<float, HEAD> y;
      each<HEAD / 32>([&](auto c) {
        simd<bf16, 32> z = q[c].template select<16, 1>(16 * i).template bit_cast_view<bf16>().read();
        y.template select<32, 1>(32 * c) = simd<float, 32>(z);
      });
      along[u * 8 + i] = reduce<float>(simd<float, HEAD>(y * mean), std::plus<>());
      const float top = std::max(hmax<float>(simd<float, HEAD>(abs(y))), 1e-30f);
      x.scale[u * 8 + i] = top / 127;
      simd<uint8_t, HEAD> z = low_bytes<HEAD>(y * (127 / top) + ROUND);
      each<HEAD / 32>([&](auto c) { x.q[c].template select<8, 1>(8 * (u * 8 + i)) = z.template bit_cast_view<u32>().template select<8, 1>(8 * c); });
    });
  });
}

using Weights = simd<float, 128>[BLOCK / 16][SHARE / 8];  // for a block of keys: [8 rows] [16 keys] each

// exp(q k / sqrt(HEAD) + shift), BIASED: + bias. scale: of the keys
template <bool BIASED>
ESIMD_INLINE void raise(Rounded& x, const int8_t* keys, float scale, float shift, simd<float, BLOCK> bias, Weights& e) {
  simd<float, 128> zero = ROUND;
  simd<float, SHARE> f = x.scale * (scale * SCALE * LOG2E), less = shift * LOG2E - f * ROUND;
  bias *= LOG2E;
  auto power = [&](auto j, auto u) {  // the same step for all rows before the next one, so that none waits for the last
    simd<float, 128>& y = e[j][u];
    each<8>([&](auto i) {
      y.template select<16, 1>(16 * i) = y.template select<16, 1>(16 * i) * float(f[u * 8 + i]) + float(less[u * 8 + i]);
      if constexpr (BIASED) y.template select<16, 1>(16 * i) += bias.template select<16, 1>(16 * j);
    });
    y = exp2(y);
  };
  constexpr int PARTS = HEAD / 32;
  ahead<BLOCK / 16 * PARTS>([&](int i) { return tile(keys, i); }, [&](auto i, auto& y) {
    constexpr int j = i / PARTS, c = i % PARTS;
    each<SHARE / 8>([&](auto u) { add_product<S8>(e[j][u], c ? e[j][u] : zero, y, x.q[c].template select<64, 1>(64 * u)); });
    if constexpr (j > 0) power(std::integral_constant<int, j - 1>{}, std::integral_constant<int, c>{});  // while the matrix unit works
  });
  each<SHARE / 8>([&](auto u) { power(std::integral_constant<int, BLOCK / 16 - 1>{}, u); });
}

// The weights of a block of keys, see raise(), as 8-bit numbers, for each query relative to the largest one, in shared local memory at `to`:
// [2 halves of the keys] [SHARE] [32 keys], and what 1 stands for at `peaks`
template <bool BIASED>
ESIMD_INLINE void weigh(Rounded& x, const int8_t* keys, float scale, float shift, simd<float, BLOCK> bias, int to, int peaks, simd<float, SHARE>& sum) {
  Weights e;
  raise<BIASED>(x, keys, scale, shift, bias, e);
  simd<float, SHARE> peak;
  each<SHARE / 8>([&](auto u) {
    auto rows_of = [&](auto j, auto g) { each<8>([&](auto i) { g(i, e[j][u].template select<16, 1>(16 * i)); }); };
    auto larger = [](auto a, auto b) { return max(a, b); };
    simd<float, 8> top = max(fold(larger(larger(e[0][u], e[1][u]), larger(e[2][u], e[3][u])), larger), simd<float, 8>(1e-30f)), to_byte = inv(top) * 255.0f;
    simd<u32, 128> n = 0;
    simd<u32, 64> p[2];
    each<BLOCK / 16>([&](auto j) {
      rows_of(j, [&](auto i, auto y) { y = y * float(to_byte[i]) + ROUND; });
      n += e[j][u].template bit_cast_view<u32>();
      rows_of(j, [&](auto i, auto y) { p[j / 2].template bit_cast_view<uint8_t>().template select<16, 1>(32 * i + j % 2 * 16) = low_bytes<16>(y); });
    });
    simd<float, 8> all = simd<u32, 8>(fold(n, [](auto a, auto b) { return a + b; }) - BLOCK * sycl::bit_cast<u32>(ROUND));
    top *= 1 / 255.0f;
    sum.template select<8, 1>(8 * u) += all * top;
    peak.template select<8, 1>(8 * u) = top;
    each<2>([&](auto h) { slm_block_store<u32, 64>(to + (h * (SHARE / 8) + u) * 256, p[h]); });
  });
  slm_block_store<float, SHARE>(peaks, peak);
}

using Half = simd<float, 128>[HEAD / 32][SHARE / 8];  // 64 channels of the output for SHARE queries: [8 rows] [16 channels] each

// 64 channels of a block's values times the weights that weigh() left, and ROUND times `sum`
ESIMD_INLINE void take(Half& out, simd<float, SHARE>& sum, const int8_t* values, int weights, int peaks) {
  simd<u32, 64> p[2][SHARE / 8];
  each<2>([&](auto h) { each<SHARE / 8>([&](auto u) { p[h][u] = slm_block_load<u32, 64>(weights + (h * (SHARE / 8) + u) * 256); }); });
  simd<float, SHARE> peak = slm_block_load<float, SHARE>(peaks);
  simd<float, 128> o[SHARE / 8], zero = ROUND;
  ahead<HEAD / 32 * 2>([&](int i) { return tile(values, i); }, [&](auto i, auto& y) {
    each<SHARE / 8>([&](auto u) { add_product<U8>(o[u], i % 2 ? o[u] : zero, y, p[i % 2][u]); });
    if constexpr (i % 2)
      each<SHARE>([&](auto r) { out[i / 2][r / 8].template select<16, 1>(16 * (r % 8)) += o[r / 8].template select<16, 1>(16 * (r % 8)) * float(peak[r]); });
  });
  sum += peak;
}

// A part of keys, see tile(), becomes the HALF of its 32 keys' parts as of values, of the first and of the last 16 channels
template <int HALF>
ESIMD_INLINE void turn(simd<uint64_t, 64> keys, simd<uint64_t, 64> (&to)[2]) {
  constexpr u32 EVEN = 0x00FF00FF, LOW = 0xFFFF;
  simd<u32, 128> x = keys.bit_cast_view<u32>().read();
  simd<u32, 32> a = x.select<32, 4>(0), b = x.select<32, 4>(1), c = x.select<32, 4>(2), d = x.select<32, 4>(3);  // [8 fours of channels] [4 keys]
  simd<u32, 32> e = (a & EVEN) | (b & EVEN) << 8, f = (a >> 8 & EVEN) | (b & ~EVEN), g = (c & EVEN) | (d & EVEN) << 8, h = (c >> 8 & EVEN) | (d & ~EVEN);
  simd<u32, 32> y[4] = {(e & LOW) | g << 16, (f & LOW) | h << 16, e >> 16 | (g & ~LOW), f >> 16 | (h & ~LOW)};  // a channel of a four each
  each<2>([&](auto i) {
    each<4>([&](auto j) { to[i].template bit_cast_view<u32>().template select<16, 4>(64 * HALF + j) = y[j].template replicate_vs_w_hs<4, 1, 4, 4>(16 * i); });
  });
}

extern "C" {
// x [rows, heads, HEAD] bf16 -> out [heads, pitch, HEAD]: each head over its root mean square, times w [HEAD], then its first 96 channels
// rotated by rope [rows, 96] = sin, cos, then all by a fixed rotation that spreads large channels: INT8 loses less. Products of q and k stay
void magi2_rope(sycl::queue* q, const bf16* x, const float* w, const float* rope, bf16* out, int rows, int heads, int pitch) {
  launch(q, rows, 1, [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
    const size_t row = it.get_global_id(0);
    simd<float, 96> angle = block_load<float, 96>(rope + row * 96, properties{alignment<64>});
    const simd<float, 48> sin = angle.select<48, 1>(0), cos = angle.select<48, 1>(48);
    const simd<float, HEAD> weight = block_load<float, HEAD>(w, properties{alignment<64>});
    simd<float, HEAD> sign = SCALE;
    each<HEAD / 32>([&](auto c) { sign.select<32, 1>(32 * c).merge(-SCALE, unpack_mask<32>(FLIPPED[c])); });
    for (int h = 0; h < heads; ++h) {
      simd<float, HEAD> v = load_run<HEAD>(x + (row * heads + h) * HEAD);
      v *= weight * rsqrt<float>(reduce<float>(simd<float, HEAD>(v * v), std::plus<>()) / HEAD + 1e-6f);
      simd<float, 48> a = v.select<48, 1>(0), b = v.select<48, 1>(48);
      v.select<48, 1>(0) = a * cos - b * sin;
      v.select<48, 1>(48) = b * cos + a * sin;
      v *= sign;
      each<7>([&](auto) {  // Hadamard's matrix
        simd<float, 64> even = v.select<64, 2>(0), odd = v.select<64, 2>(1);
        v.select<64, 1>(0) = even + odd;
        v.select<64, 1>(64) = even - odd;
      });
      store_run<HEAD>(out + (size_t(h) * pitch + row) * HEAD, v);
    }
  });
}

// The virtual keys and values, 64 of them a block again. queries [KV_HEADS, n, HEAD] INT8 with a scale each, n a multiple of 8; k, v and k_scale as
// magi2_near wants them; near_scale [KV_HEADS] -> near_k, near_v [KV_HEADS, n, width / BLOCK, BLOCK * HEAD] INT8, alike; total [KV_HEADS, n, width]:
// log of the sum of a block's weights; bias, alike: total less the virtual key's logit
void magi2_glance(sycl::queue* q, const int8_t* queries, const float* q_scale, const int8_t* k, const float* k_scale, const int8_t* v, int8_t* near_k,
                  int8_t* near_v, const float* near_scale, float* total, float* bias, int n, int blocks, int width) {
  launch(q, size_t(KV_HEADS) * blocks, n / 8, [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
    const size_t block = it.get_group(0);
    const int h = block / blocks, b = block % blocks, at = b % BLOCK, first = h * n + it.get_local_id(0) * 8;
    const int8_t *keys = k + block * BLOCK * HEAD, *values = v + block * BLOCK * HEAD;
    simd<u32, 64> r[HEAD / 32];  // [8 rows] [32 channels] each
    each<HEAD / 32>([&](auto c) { r[c] = load_2d<u32, 8, 8>(reinterpret_cast<const u32*>(queries), HEAD - 1, KV_HEADS * n - 1, HEAD - 1, c * 8, first, CACHED); });
    const simd<float, 8> scale = block_load<float, 8>(q_scale + first, properties{alignment<4>}) * SCALE, f = scale * k_scale[block];
    simd<float, 128> p[BLOCK / 16], zero = ROUND;  // [8 rows] [16 keys] each
    ahead<BLOCK / 16 * HEAD / 32>([&](int i) { return tile(keys, i); }, [&](auto i, auto& y) {
      constexpr int j = i / (HEAD / 32), c = i % (HEAD / 32);
      add_product<S8>(p[j], c ? p[j] : zero, y, r[c]);
    });
    simd<u32, 64> w[2];  // [8 rows] [32 keys] each
    simd<float, 8> sums, part, logit = 0;
    each<8>([&](auto i) {
      simd<float, BLOCK> y;
      each<BLOCK / 16>([&](auto j) { y.template select<16, 1>(16 * j) = p[j].template select<16, 1>(16 * i) - ROUND; });
      const float top = hmax<float>(y);
      y = exp2(simd<float, BLOCK>((y - top) * (float(f[i]) * LOG2E))) * 255.0f + ROUND;
      const float all = reduce<u32>(simd<u32, BLOCK>(y.template bit_cast_view<u32>()), std::plus<>()) - BLOCK * sycl::bit_cast<u32>(ROUND);
      part[i] = 1 / all;
      sums[i] = sycl::ext::intel::esimd::log<float>(all * (1 / 255.0f)) + top * float(f[i]);
      simd<uint8_t, BLOCK> z = low_bytes<BLOCK>(y);
      each<2>([&](auto m) { w[m].template bit_cast_view<uint8_t>().template select<32, 1>(32 * i) = z.template select<32, 1>(32 * m); });
    });
    auto mine = [&](int8_t* x, int i) { return reinterpret_cast<uint8_t*>(x) + (size_t(first + i) * (width / BLOCK) + b / BLOCK) * BLOCK * HEAD; };
    // f(row, 16 channels of its average as INT8 in the lowest bytes)
    auto average = [&](simd<float, 128>& o, float ratio, auto f) {
      each<8>([&](auto i) { f(i, simd<float, 16>((o.template select<16, 1>(16 * i) - ROUND) * (float(part[i]) * ratio) + ROUND)); });
    };
    ahead<HEAD / 16 * 2>([&](int i) { return tile(values, i); }, [&](auto i, auto& y) {
      add_product<U8>(p[0], i % 2 ? p[0] : zero, y, w[i % 2]);
      if constexpr (i % 2)
        average(p[0], 1, [&](auto row, auto z) {
          scatter<uint8_t, 16>(mine(near_v, row) + (i - 1 + at / 32) * 512 + at % 32 / 4 * 64 + at % 4, simd<u32, 16>(0, 4), low_bytes<16>(z));
        });
    });
    simd<u32, 32> near[8];  // the virtual keys
    each<HEAD / 32>([&](auto c) {
      p[0] = p[1] = ROUND;
      each<2>([&](auto m) {
        simd<uint64_t, 64> y[2];
        each<2>([&](auto j) { turn<j>(tile(keys, (2 * m + j) * (HEAD / 32) + c), y); });
        each<2>([&](auto half) { add_product<U8>(p[half], p[half], y[half], w[m]); });
      });
      each<2>([&](auto half) {
        average(p[half], k_scale[block] / near_scale[h], [&](auto i, auto z) {
          near[i].template bit_cast_view<uint8_t>().template select<16, 1>(32 * c + 16 * half) = low_bytes<16>(z);
          simd<int8_t, 16> a = r[c].template bit_cast_view<int8_t>().template select<16, 1>(32 * i + 16 * half);
          logit[i] += reduce<float>(simd<float, 16>((z - ROUND) * simd<float, 16>(a)), std::plus<>());
        });
      });
    });
    each<8>([&](auto i) {
      u32* to = reinterpret_cast<u32*>(mine(near_k, i) + at / 16 * 2048 + at % 16 * 4);
      each<2>([&](auto j) { scatter<u32, 16>(to + j * 256, simd<u32, 16>(0, 64), simd<u32, 16>(near[i].template select<16, 1>(16 * j))); });
    });
    simd<uint64_t, 8> place = (simd<uint64_t, 8>(first, 1) * width + b) * 4;
    scatter<float, 8>(total, place, sums);
    scatter<float, 8>(bias, place, simd<float, 8>(sums - logit * scale * near_scale[h]));
  });
}

// Sets the bits of the blocks that count key by key. queries [heads, rows, HEAD] bf16; near_k, near_scale, bias from magi2_glance for the mean queries
// of [heads, groups]; level [heads, groups]: taken off all logits; mean [KV_HEADS, HEAD] of the keys; sinks [heads]: logits that go nowhere;
// share: see above, in millionths; wanted [heads, teams, near_blocks * 4]: a bit for each of 16 blocks
void magi2_choose(sycl::queue* q, const bf16* queries, const int8_t* near_k, const float* near_scale, const float* bias, const float* level, const float* mean,
                  const float* sinks, u32* wanted, int heads, int rows, int near_blocks, int share) {
  const int groups = (rows + GROUP - 1) / GROUP, teams = (rows + CREW * SHARE - 1) / (CREW * SHARE);
  launch(q, size_t(heads) * groups, GROUP / SHARE, [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
    const size_t group = it.get_group(0);
    const int h = group / groups, me = it.get_local_id(0), first = group % groups * GROUP + me * SHARE, kv = h * KV_HEADS / heads;
    if (first >= rows) return;
    Rounded x;
    simd<float, SHARE> limit;
    round(queries + size_t(h) * rows * HEAD, rows, first, block_load<float, HEAD>(mean + kv * HEAD, properties{alignment<64>}), x, limit);
    limit = exp(simd<float, SHARE>(sinks[h] - level[group] - limit * SCALE));
    Weights e;
    auto all = [&](auto f) {
      for (int b = 0; b < near_blocks; ++b) {
        const size_t at = (group * near_blocks + b) * BLOCK;
        each<4>([&](auto i) { prefetch<uint64_t, 64>(reinterpret_cast<const uint64_t*>(near_k + (at + BLOCK) * HEAD) + (me % 4 * 4 + i) * 64, CACHED); });
        raise<true>(x, near_k + at * HEAD, near_scale[kv], -level[group], block_load<float, BLOCK>(bias + at, properties{alignment<64>}), e);
        f(b);
      }
    };
    all([&](int) {
      each<SHARE / 8>([&](auto u) { limit.select<8, 1>(8 * u) += fold(simd<float, 128>(e[0][u] + e[1][u] + e[2][u] + e[3][u]), [](auto a, auto b) { return a + b; }); });
    });
    limit *= share * 1e-6f;
    limit.merge(1e38f, simd<int, SHARE>(first, 1) >= rows);
    all([&](int b) {
      simd<u32, 4> bits;
      each<BLOCK / 16>([&](auto j) {
        simd<uint16_t, 16> hit = 0;
        each<SHARE>([&](auto i) { hit.merge(1, e[j][i / 8].template select<16, 1>(16 * (i % 8)) > float(limit[i])); });
        bits[j] = pack_mask(simd_mask<16>(hit != 0));
      });
      atomic_update<atomic_op::bit_or, u32, 4>(wanted + (size_t(h) * teams + first / (CREW * SHARE)) * near_blocks * 4 + b * 4, simd<u32, 4>(0, 4), bits);
    });
  });
}

// Attention to all keys, or to the wanted blocks' keys and the other blocks' virtual ones: near_k ... level as in magi2_choose.
// k, v [KV_HEADS, blocks, BLOCK * HEAD] INT8 in the order of tile(), the keys without mean, with a scale [KV_HEADS, blocks], the values with one for each channel
// [KV_HEADS, HEAD]; gate [rows, heads]: for the result -> out [rows, heads, HEAD] bf16.
// Half of a group's threads weigh keys, two blocks at a time, while the other half takes the values of the two blocks before
void magi2_near(sycl::queue* q, const bf16* queries, const int8_t* k, const float* scales, const int8_t* v, const float* v_scale, const int8_t* near_k,
                const int8_t* near_v, const float* near_scale, const float* bias, const float* level, const u32* wanted, const float* mean, const float* sinks,
                const float* gate, bf16* out, int heads, int rows, int tokens) {
  constexpr int WEIGHTS = SHARE * BLOCK, PEAKS = 2 * 2 * CREW * WEIGHTS, SUMS = PEAKS + 2 * 2 * CREW * SHARE * 4;  // in shared local memory
  const int teams = (rows + CREW * SHARE - 1) / (CREW * SHARE), groups = (rows + GROUP - 1) / GROUP;
  const int blocks = (tokens + BLOCK - 1) / BLOCK, near_blocks = wanted ? (blocks + BLOCK - 1) / BLOCK : 0, windows = (blocks + BLOCK - 1) / BLOCK * 4;
  launch(q, size_t(heads) * teams, 4 * CREW, [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
    slm_init<SUMS + 2 * CREW * SHARE * 4>();
    const int h = it.get_group(0) / teams, team = it.get_group(0) % teams, me = it.get_local_id(0), part = me % CREW, side = me / CREW % 2;
    const int first = (team * CREW + part) * SHARE, kv = h * KV_HEADS / heads;
    const size_t group = h * groups + first / GROUP;
    auto block = [&](const int8_t* x, const int8_t* near, int b) {  // the virtual ones come after the last block
      return b < blocks ? x + (size_t(kv) * blocks + b) * BLOCK * HEAD : near + (group * near_blocks + b - blocks) * BLOCK * HEAD;
    };
    const float base = wanted ? level[group] : 0;
    const u32* mine = wanted + it.get_group(0) * windows;

    int window = -1, near = blocks;
    u32 bits = 0;
    auto next = [&] {  // the next block to compute, or -1
      while (!bits) {
        if (++window >= windows) return near < blocks + near_blocks ? near++ : -1;
        bits = wanted ? mine[window] : 0xFFFF >> std::clamp(window * 16 + 16 - blocks, 0, 16);
      }
      const int b = window * 16 + int(fbl(bits));
      bits &= bits - 1;
      return b;
    };
    // f(two blocks to weigh, two to take, where the weights of the first go in shared local memory) until all is done
    auto two = [&] {
      simd<int, 2> b;
      each<2>([&](auto i) { b[i] = next(); });
      return b;
    };
    auto walk = [&](auto f) {
      simd<int, 2> last = -1, now = two();
      for (int turn = 0; now[0] >= 0 || last[0] >= 0; turn ^= 1) {
        const simd<int, 2> ahead = two();
        const int coming = simd<int, 2>(me < 2 * CREW ? ahead : now)[side];
        if (coming >= 0)
          each<4>([&](auto i) { prefetch<uint64_t, 64>(reinterpret_cast<const uint64_t*>(me < 2 * CREW ? block(k, near_k, coming) : block(v, near_v, coming)) + (me % 4 * 4 + i) * 64, CACHED); });
        f(now, last, turn);
        barrier();
        last = now;
        now = ahead;
      }
    };
    auto place = [&](int turn, int which) { return (turn * 2 + which) * CREW + part; };

    if (me < 2 * CREW) {
      Rounded x;
      simd<float, SHARE> sum;
      round(queries + size_t(h) * rows * HEAD, rows, first, block_load<float, HEAD>(mean + kv * HEAD, properties{alignment<64>}), x, sum);
      sum = exp(simd<float, SHARE>(sinks[h] - base - sum * SCALE)) - (blocks * BLOCK - tokens) * exp<float>(-base);  // less the keys that only
      if (side) sum = 0;                                                                                             // fill the last block: zeros
      walk([&](simd<int, 2> now, simd<int, 2>, int turn) {
        const int b = now[side], at = place(turn, side);
        if (b >= blocks) {
          simd<float, BLOCK> more = block_load<float, BLOCK>(bias + (group * near_blocks + b - blocks) * BLOCK, properties{alignment<64>});
          simd<u32, 4> drop = block_load<u32, 4>(mine + (b - blocks) * 4, properties{alignment<4>});
          each<4>([&](auto i) { more.template select<16, 1>(16 * i).merge(-1e30f, unpack_mask<16>(u32(drop[i]))); });
          weigh<true>(x, block(k, near_k, b), near_scale[kv], -base, more, at * WEIGHTS, PEAKS + at * SHARE * 4, sum);
        } else if (b >= 0) {
          weigh<false>(x, block(k, near_k, b), scales[size_t(kv) * blocks + b], -base, 0, at * WEIGHTS, PEAKS + at * SHARE * 4, sum);
        }
      });
      slm_block_store<float, SHARE>(SUMS + me * SHARE * 4, sum);
      barrier();
      return;
    }
    Half o;
    simd<float, SHARE> zeros = 0;
    each<HEAD / 32>([&](auto c) { each<SHARE / 8>([&](auto u) { o[c][u] = 0; }); });
    walk([&](simd<int, 2>, simd<int, 2> last, int turn) {
      each<2>([&](auto i) {
        const int at = place(turn ^ 1, i);
        if (last[i] >= 0) take(o, zeros, block(v, near_v, last[i]) + side * BLOCK * 64, at * WEIGHTS, PEAKS + at * SHARE * 4);
      });
    });
    barrier();
    simd<float, SHARE> sum = slm_block_load<float, SHARE>(SUMS + part * SHARE * 4) + slm_block_load<float, SHARE>(SUMS + (CREW + part) * SHARE * 4);
    zeros *= ROUND;
    simd<float, 64> channel = block_load<float, 64>(v_scale + kv * HEAD + side * 64, properties{alignment<64>});
    each<SHARE>([&](auto i) {
      const size_t row = first + i;
      if (row >= size_t(rows)) return;
      simd<float, 64> y;
      each<4>([&](auto c) { y.template select<16, 1>(16 * c) = o[c][i / 8].template select<16, 1>(16 * (i % 8)) - float(zeros[i]); });
      store_run<64>(out + (row * heads + h) * HEAD + side * 64, y * channel * (gate[row * heads + h] / float(sum[i])));
    });
  });
}
}
