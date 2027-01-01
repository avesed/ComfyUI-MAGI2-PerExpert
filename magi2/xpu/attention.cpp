// Attention on Xe2 (Arc B580) in explicit SIMD, with matrix instructions (XMX): INT8 for queries x keys and weights x values. Sparse, if asked:
// keys come in blocks of 64, and for every group of 512 queries of a head each block also exists as one virtual key and value, made with
// the group's mean query (arXiv 2612.08952). A block that gets more than a given share of a query's attention is computed key by key,
// the others by their virtual key, in bf16. Built by build.sh.
#include "common.hpp"

constexpr auto BF = xmx::dpas_argument_type::bf16, S8 = xmx::dpas_argument_type::s8, U8 = xmx::dpas_argument_type::u8;
constexpr int KV_HEADS = 8, HEAD = 128, PITCH = HEAD * 2 - 1;
constexpr int BLOCK = 64, GROUP = 512;
constexpr int ROWS = 16, TEAM = 8;  // in magi2_far a thread has ROWS queries; a TEAM of them wants the same blocks
constexpr int SHARE = 32, CREW = 4;  // in magi2_near SHARE, for the same ROWS * TEAM queries
constexpr float SCALE = 0.08838834764831845f, LOG2E = 1.4426950408889634f;  // 1 / sqrt(HEAD)
constexpr int AHEAD = 2;  // parts of keys or values on their way while one is multiplied
constexpr u32 FLIPPED[HEAD / 32] = {0x9E3779B9, 0x7F4A7C15, 0xF39CC060, 0x5CEDC834};  // channels whose sign changes, at random
constexpr properties TILE{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>, alignment<64>};
constexpr properties CACHED{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};

template <int N>
ESIMD_INLINE simd<float, N> multiply(simd<float, N> sum, simd<uint64_t, 64> b, simd<u32, 64> a) {
  return xmx::dpas<8, 8, float, float, uint64_t, u32, BF, BF>(sum, b, a);
}

// 16 rows of x [rows, HEAD], 16 channels from c on: [8 pairs of channels] [16 rows], to multiply queries with
ESIMD_INLINE simd<uint64_t, 64> across(const bf16* x, int rows, int row, int c) {
  simd<u32, 128> y = load_2d<u32, 8, 16, 1, true>(reinterpret_cast<const u32*>(x), PITCH, rows - 1, PITCH, c / 2, row, CACHED);
  return y.bit_cast_view<uint64_t>().read();
}

// 16 rows of x, twice 16 channels from c on: [8 pairs of rows] [16 channels] each, to multiply weights with
ESIMD_INLINE simd<uint64_t, 128> along(const bf16* x, int rows, int row, int c) {
  simd<uint16_t, 512> y = load_2d<uint16_t, 16, 16, 2, false, true>(reinterpret_cast<const uint16_t*>(x), PITCH, rows - 1, PITCH, c, row, CACHED);
  return y.bit_cast_view<uint64_t>().read();
}

// Of a block of INT8 keys or values the i-th part for a matrix instruction. Keys: [4 x 16 keys] [4 x 32 channels] parts of [8 fours of
// channels] [16 keys]; values: [8 x 16 channels] [2 x 32 keys] parts of [8 fours of keys] [16 channels]
ESIMD_INLINE simd<uint64_t, 64> tile(const int8_t* block, int i) {
  return block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(block) + i * 64, TILE);
}

struct Keys {
  const bf16 *k, *v;  // [rows, HEAD]
  int rows;
};
struct Rows {
  simd<u32, 8 * ROWS> q[HEAD / 16];           // [ROWS] [16 channels]
  simd<float, 128> out[HEAD / 16][ROWS / 8];  // [8 rows] [16 channels] each
  simd<float, ROWS> sum;
};
struct Weights {
  simd<float, 128> p[ROWS / 8];  // [8 rows] [16 keys] each
  simd<uint64_t, 128> v;         // the first of the keys' values
};

// f(row, its 16 weights) for all rows
template <class F>
ESIMD_INLINE void each_row(Weights& w, F f) {
  each<ROWS>([&](auto i) { f(i, w.p[i / 8].template select<16, 1>(16 * (i % 8))); });
}

// The next 16 keys and values from `row` on their way to the core, by all threads of the team
ESIMD_INLINE void fetch(const Keys& x, int row, int me) {
  prefetch_2d<u32, 16, 16>(reinterpret_cast<const u32*>(me & 4 ? x.v : x.k), PITCH, x.rows - 1, PITCH, me % 4 * 16, row, CACHED);
}

// exp(q k / sqrt(HEAD) + bias) for 16 keys from `row` on
template <bool VALUES = true>
ESIMD_INLINE void weigh(Rows& r, const Keys& x, int row, simd<float, 16> bias, Weights& w) {
  each<ROWS / 8>([&](auto u) { w.p[u] = 0; });
  simd<uint64_t, 64> k = across(x.k, x.rows, row, 0);
  each<HEAD / 16>([&](auto c) {
    simd<uint64_t, 64> next;  // on its way while k is multiplied
    if constexpr (c + 1 < HEAD / 16) next = across(x.k, x.rows, row, c * 16 + 16);
    else if constexpr (VALUES) w.v = along(x.v, x.rows, row, 0);
    each<ROWS / 8>([&](auto u) { w.p[u] = multiply(w.p[u], k, r.q[c].template select<64, 1>(64 * u)); });
    k = next;
  });
  each_row(w, [&](auto, auto y) { y = exp(simd<float, 16>(y * SCALE + bias)); });
}

ESIMD_INLINE void add_up(simd<float, ROWS>& sum, Weights& w) {
  each_row(w, [&](auto i, auto y) { sum[i] += reduce<float>(simd<float, 16>(y), std::plus<>()); });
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

// The weights of a block of keys as 8-bit numbers, for each query relative to the largest one, in shared local memory at `to`:
// [2 halves of the keys] [SHARE] [32 keys], and what 1 stands for at `peaks`. scale: of the keys; shift: added to the logits
ESIMD_INLINE void weigh(Rounded& x, const int8_t* keys, float scale, float shift, int to, int peaks, simd<float, SHARE>& sum) {
  simd<float, 128> e[BLOCK / 16][SHARE / 8], zero = ROUND;  // [8 rows] [16 keys] each
  simd<float, SHARE> f = x.scale * (scale * SCALE * LOG2E), less = shift * LOG2E - f * ROUND, peak;
  auto raise = [&](auto j, auto u) {  // logits become weights; the same step for all rows before the next one, so that none waits for the last
    simd<float, 128>& y = e[j][u];
    each<8>([&](auto i) { y.template select<16, 1>(16 * i) = y.template select<16, 1>(16 * i) * float(f[u * 8 + i]) + float(less[u * 8 + i]); });
    y = exp2(y);
  };
  constexpr int PARTS = HEAD / 32;
  ahead<BLOCK / 16 * PARTS>([&](int i) { return tile(keys, i); }, [&](auto i, auto& y) {
    constexpr int j = i / PARTS, c = i % PARTS;
    each<SHARE / 8>([&](auto u) { add_product<S8>(e[j][u], c ? e[j][u] : zero, y, x.q[c].template select<64, 1>(64 * u)); });
    if constexpr (j > 0) raise(std::integral_constant<int, j - 1>{}, std::integral_constant<int, c>{});  // while the matrix unit works
  });
  each<SHARE / 8>([&](auto u) { raise(std::integral_constant<int, BLOCK / 16 - 1>{}, u); });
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

// Takes the values of the 16 keys from `row` on
ESIMD_INLINE void take(Rows& r, const Keys& x, int row, Weights& w) {
  add_up(r.sum, w);
  simd<bf16, 128> p[ROWS / 8];
  each<ROWS / 8>([&](auto u) { p[u] = w.p[u]; });
  each<HEAD / 32>([&](auto c) {
    simd<uint64_t, 128> next;
    if constexpr (c + 1 < HEAD / 32) next = along(x.v, x.rows, row, c * 32 + 32);
    each<2>([&](auto h) {
      each<ROWS / 8>([&](auto u) {
        simd<float, 128>& out = r.out[2 * c + h][u];
        out = multiply(out, w.v.template select<64, 1>(64 * h), p[u].template bit_cast_view<u32>().read());
      });
    });
    w.v = next;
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

// The virtual keys and values. queries [KV_HEADS, n, HEAD] bf16, n a multiple of 8; k, v [KV_HEADS, tokens, HEAD] bf16
// -> near_k, near_v [KV_HEADS, n, blocks, HEAD] bf16, total [KV_HEADS, n, width]: log of the sum of a block's weights, bias, alike:
// total less the virtual key's logit
void magi2_glance(sycl::queue* q, const bf16* queries, const bf16* k, const bf16* v, bf16* near_k, bf16* near_v, float* total, float* bias,
                  int n, int tokens, int width) {
  const int blocks = (tokens + BLOCK - 1) / BLOCK;
  launch(q, size_t(KV_HEADS) * blocks, n / 8, [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
    const int h = it.get_group(0) / blocks, b = it.get_group(0) % blocks, first = h * n + it.get_local_id(0) * 8;
    const Keys x{k + size_t(h) * tokens * HEAD, v + size_t(h) * tokens * HEAD, tokens};
    simd<u32, 64> r[HEAD / 16];
    each<HEAD / 16>([&](auto c) {
      r[c] = load_2d<u32, 8, 8>(reinterpret_cast<const u32*>(queries), PITCH, KV_HEADS * n - 1, PITCH, c * 8, first, CACHED);
    });
    simd<float, 128> p[BLOCK / 16];  // [8 rows] [16 keys] each
    each<BLOCK / 16>([&](auto j) {
      p[j] = 0;
      each<HEAD / 16>([&](auto c) { p[j] = multiply(p[j], across(x.k, tokens, b * BLOCK + j * 16, c * 16), r[c]); });
    });
    simd<float, 8> sums, logit = 0;
    each<8>([&](auto i) {
      simd<float, BLOCK> y;
      each<BLOCK / 16>([&](auto j) { y.template select<16, 1>(16 * j) = p[j].template select<16, 1>(16 * i) * SCALE; });
      const float top = hmax<float>(y);
      y = exp(simd<float, BLOCK>(y - top));
      simd<float, 1> sum = reduce<float>(y, std::plus<>());
      y *= 1 / float(sum[0]);
      each<BLOCK / 16>([&](auto j) { p[j].template select<16, 1>(16 * i) = y.template select<16, 1>(16 * j); });
      sums.template select<1, 1>(i) = log(sum) + top;
    });
    simd<bf16, 128> w[BLOCK / 16];
    each<BLOCK / 16>([&](auto j) { w[j] = p[j]; });
    each<2>([&](auto values) {
      each<HEAD / 32>([&](auto c) {
        simd<float, 128> o[2] = {0, 0};  // [8 rows] [16 channels] each
        each<BLOCK / 16>([&](auto j) {
          simd<uint64_t, 128> y = along(values ? x.v : x.k, tokens, b * BLOCK + j * 16, c * 32);
          each<2>([&](auto i) { o[i] = multiply(o[i], y.template select<64, 1>(64 * i), w[j].template bit_cast_view<u32>().read()); });
        });
        simd<bf16, 128> z[2] = {o[0], o[1]};
        each<8>([&](auto i) {
          simd<bf16, 32> y;
          each<2>([&](auto j) { y.template select<16, 1>(16 * j) = z[j].template select<16, 1>(16 * i); });
          block_store<u32, 16>(reinterpret_cast<u32*>((values ? near_v : near_k) + (size_t(first + i) * blocks + b) * HEAD + c * 32),
                               y.template bit_cast_view<u32>().read(), properties{alignment<4>});
          if constexpr (!values) {
            simd<u32, 16> a;
            each<2>([&](auto j) { a.template select<8, 1>(8 * j) = r[2 * c + j].template select<8, 1>(8 * i); });
            simd<float, 32> both = simd<float, 32>(y) * simd<float, 32>(a.template bit_cast_view<bf16>().read());
            logit[i] += reduce<float>(both, std::plus<>());
          }
        });
      });
    });
    simd<uint64_t, 8> at = (simd<uint64_t, 8>(first, 1) * width + b) * 4;
    scatter<float, 8>(total, at, sums);
    scatter<float, 8>(bias, at, simd<float, 8>(sums - logit * SCALE));
  });
}

// The blocks that count by their virtual keys. queries [heads, rows, HEAD] bf16; near_k, near_v and bias from magi2_glance for the mean queries
// of [heads, groups], but bias less level [heads, groups]: this is taken off all logits; mean [KV_HEADS, HEAD] of the keys; sinks [heads]:
// logits that go nowhere; blocks from `fixed` on are always wanted; share: see above, in millionths -> wanted [heads, teams, windows]: a bit
// for each of 16 blocks; out [heads, rows, HEAD], sum [heads, rows]: of the weights
void magi2_far(sycl::queue* q, const bf16* queries, const bf16* near_k, const bf16* near_v, const float* bias, const float* level, const float* mean,
               const float* sinks, u32* wanted, float* out, float* sum, int heads, int rows, int blocks, int fixed, int share) {
  const int teams = (rows + TEAM * ROWS - 1) / (TEAM * ROWS), groups = (rows + GROUP - 1) / GROUP, windows = (blocks + 15) / 16;
  launch(q, size_t(heads) * teams, TEAM, [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
    slm_init<2 * TEAM * 4>();
    const int h = it.get_group(0) / teams, me = it.get_local_id(0), first = (it.get_group(0) % teams * TEAM + me) * ROWS;
    const int kv = h * KV_HEADS / heads, group = h * groups + first / GROUP;
    const Keys near{near_k + size_t(group) * blocks * HEAD, near_v + size_t(group) * blocks * HEAD, blocks};
    const float* near_bias = bias + size_t(group) * windows * 16;
    Rows r;
    r.sum = 0;
    simd<float, ROWS> limit = 0;
    each<HEAD / 16>([&](auto c) {
      r.q[c] = load_2d<u32, 8, ROWS>(reinterpret_cast<const u32*>(queries + size_t(h) * rows * HEAD), PITCH, rows - 1, PITCH, c * 8, first, CACHED);
      simd<float, 16> y = block_load<float, 16>(mean + kv * HEAD + c * 16, properties{alignment<4>});
      each<ROWS>([&](auto i) {
        simd<bf16, 16> x = r.q[c].template select<8, 1>(8 * i).template bit_cast_view<bf16>().read();
        limit[i] += reduce<float>(simd<float, 16>(simd<float, 16>(x) * y), std::plus<>());
      });
    });
    limit = exp(simd<float, ROWS>(sinks[h] - level[group] - limit * SCALE));

    Weights w;
    for (int from = 0; from < blocks; from += 16) {
      fetch(near, from + 16, me);
      weigh<false>(r, near, from, block_load<float, 16>(near_bias + from, properties{alignment<4>}), w);
      add_up(limit, w);
    }
    limit *= share * 1e-6f;
    limit.merge(1e38f, simd<int, ROWS>(first, 1) >= rows);

    each<HEAD / 16>([&](auto c) { each<ROWS / 8>([&](auto u) { r.out[c][u] = 0; }); });
    for (int from = 0; from < blocks; from += 16) {
      fetch(near, from + 16, me);
      weigh(r, near, from, block_load<float, 16>(near_bias + from, properties{alignment<4>}), w);
      simd<uint16_t, 16> hit = 0;
      each_row(w, [&](auto i, auto y) { hit.merge(1, y > limit.template replicate_w<16, 1>(i)); });
      const int window = from / 16, wishes = window % 2 * TEAM * 4;
      slm_block_store<u32, 1>(wishes + me * 4, simd<u32, 1>(pack_mask(simd_mask<16>(hit != 0))));
      barrier();
      simd<u32, TEAM> all = slm_block_load<u32, TEAM>(wishes);
      u32 bits = 0;
      each<TEAM>([&](auto i) { bits |= u32(all[i]); });
      if (from + 16 > fixed) bits |= from >= fixed ? 0xFFFF : 0xFFFF & 0xFFFF << (fixed - from);
      if (from + 16 > blocks) bits &= 0xFFFF >> (from + 16 - blocks);
      if (me == 0) block_store<u32, 1>(wanted + it.get_group(0) * windows + window, simd<u32, 1>(bits), properties{alignment<4>});
      simd_mask<16> drop = unpack_mask<16>(bits);
      each_row(w, [&](auto, auto y) { y.merge(0.0f, drop); });
      take(r, near, from, w);
    }
    each<ROWS>([&](auto i) {
      if (first + i >= rows) return;
      const size_t at = size_t(h) * rows + first + i;
      block_store<float, 1>(sum + at, simd<float, 1>(float(r.sum[i])), properties{alignment<4>});
      each<HEAD / 16>([&](auto c) {
        block_store<float, 16>(out + at * HEAD + c * 16, simd<float, 16>(r.out[c][i / 8].template select<16, 1>(16 * (i % 8))), properties{alignment<64>});
      });
    });
  });
}

// The blocks that are computed key by key: all, or the wanted ones, and then `out` and `sum` of magi2_far are added and level is as there.
// k, v [KV_HEADS, blocks, BLOCK * HEAD] INT8 in the order of tile(), the keys without mean, with a scale [KV_HEADS, blocks], the values with one for each channel
// [KV_HEADS, HEAD]; gate [rows, heads]: for the result -> out [rows, heads, HEAD] bf16.
// Half of a group's threads weigh keys, two blocks at a time, while the other half takes the values of the two blocks before
void magi2_near(sycl::queue* q, const bf16* queries, const int8_t* k, const float* scales, const int8_t* v, const float* v_scale, const float* mean,
                const float* sinks, const float* gate, const float* level, const u32* wanted, const float* far, const float* far_sum, bf16* out,
                int heads, int rows, int tokens) {
  constexpr int WEIGHTS = SHARE * BLOCK, PEAKS = 2 * 2 * CREW * WEIGHTS, SUMS = PEAKS + 2 * 2 * CREW * SHARE * 4;  // in shared local memory
  const int teams = (rows + CREW * SHARE - 1) / (CREW * SHARE), groups = (rows + GROUP - 1) / GROUP;
  const int blocks = (tokens + BLOCK - 1) / BLOCK, windows = (blocks + 15) / 16;
  launch(q, size_t(heads) * teams, 4 * CREW, [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
    slm_init<SUMS + 2 * CREW * SHARE * 4>();
    const int h = it.get_group(0) / teams, team = it.get_group(0) % teams, me = it.get_local_id(0), part = me % CREW, side = me / CREW % 2;
    const int first = (team * CREW + part) * SHARE, kv = h * KV_HEADS / heads;
    auto block = [&](const int8_t* x, int b) { return x + (size_t(kv) * blocks + b) * BLOCK * HEAD; };
    const float base = wanted ? level[h * groups + first / GROUP] : 0;

    int window = -1;
    u32 bits = 0;
    auto next = [&] {  // the next block to compute, or -1
      while (!bits) {
        if (++window >= windows) return -1;
        bits = wanted ? u32(simd<u32, 1>(block_load<u32, 1>(wanted + it.get_group(0) * windows + window, properties{alignment<4>}))[0])
                      : 0xFFFF >> std::max(window * 16 + 16 - blocks, 0);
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
          each<4>([&](auto i) { prefetch<uint64_t, 64>(reinterpret_cast<const uint64_t*>(block(me < 2 * CREW ? k : v, coming)) + (me % 4 * 4 + i) * 64, CACHED); });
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
        if (b >= 0) weigh(x, block(k, b), scales[size_t(kv) * blocks + b], -base, at * WEIGHTS, PEAKS + at * SHARE * 4, sum);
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
        if (last[i] >= 0) take(o, zeros, block(v, last[i]) + side * BLOCK * 64, at * WEIGHTS, PEAKS + at * SHARE * 4);
      });
    });
    barrier();
    simd<float, SHARE> sum = slm_block_load<float, SHARE>(SUMS + part * SHARE * 4) + slm_block_load<float, SHARE>(SUMS + (CREW + part) * SHARE * 4);
    zeros *= ROUND;
    simd<float, 64> channel = block_load<float, 64>(v_scale + kv * HEAD + side * 64, properties{alignment<64>});
    each<SHARE>([&](auto i) {
      const size_t row = first + i, at = size_t(h) * rows + row;
      if (row >= size_t(rows)) return;
      simd<float, 64> y;
      each<4>([&](auto c) { y.template select<16, 1>(16 * c) = o[c][i / 8].template select<16, 1>(16 * (i % 8)) - float(zeros[i]); });
      float all = sum[i];
      if (wanted) {
        y += block_load<float, 64>(far + at * HEAD + side * 64, properties{alignment<64>});
        all += far_sum[at];
      }
      store_run<64>(out + (row * heads + h) * HEAD + side * 64, y * channel * (gate[row * heads + h] / all));
    });
  });
}
}
