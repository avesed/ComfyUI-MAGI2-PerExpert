// Sparse attention on Xe2 (Arc B580) in explicit SIMD, with matrix instructions (XMX): INT8 for queries x keys, bf16 for the rest.
// Keys come in blocks of 64. For every group of 512 queries of a head each block also exists as one virtual key and value, made with
// the group's mean query (arXiv 2612.08952). A block that gets more than a given share of a query's attention is computed key by key,
// the others by their virtual key. Built by build.sh.
#include "common.hpp"

constexpr auto BF = xmx::dpas_argument_type::bf16, S8 = xmx::dpas_argument_type::s8;
constexpr int KV_HEADS = 8, HEAD = 128, PITCH = HEAD * 2 - 1;
constexpr int BLOCK = 64, GROUP = 512;
constexpr int ROWS = 16, TEAM = 8;             // a thread has ROWS queries, a TEAM computes the same blocks
constexpr int WINDOWS = 1008, WISHES = WINDOWS * 4;  // of 16 blocks, at most; where in shared local memory the team agrees on one
constexpr float SCALE = 0.08838834764831845f;  // 1 / sqrt(HEAD)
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

// As across() for INT8 and 32 channels: [8 fours of channels] [16 rows]
ESIMD_INLINE simd<uint64_t, 64> across(const int8_t* x, int rows, int row, int c) {
  simd<u32, 128> y = load_2d<u32, 8, 16, 1, true>(reinterpret_cast<const u32*>(x), HEAD - 1, rows - 1, HEAD - 1, c / 4, row, CACHED);
  return y.bit_cast_view<uint64_t>().read();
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
struct Rounded {
  simd<u32, 8 * ROWS> q[HEAD / 32];  // INT8 [ROWS] [32 channels]
  simd<float, ROWS> scale;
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
ESIMD_INLINE void fetch(const int8_t* k, const Keys& x, int row, int me) {
  if (me < 4) prefetch_2d<u32, 16, 16>(reinterpret_cast<const u32*>(x.v), PITCH, x.rows - 1, PITCH, me * 16, row, CACHED);
  else if (me < 6) prefetch_2d<u32, 16, 16>(reinterpret_cast<const u32*>(k), HEAD - 1, x.rows - 1, HEAD - 1, me % 4 * 16, row, CACHED);
}

// The queries as INT8, a scale for each
ESIMD_INLINE void round(Rows& r, Rounded& x) {
  each<ROWS>([&](auto i) {
    simd<float, HEAD> y;
    each<HEAD / 16>([&](auto c) {
      simd<bf16, 16> z = r.q[c].template select<8, 1>(8 * i).template bit_cast_view<bf16>().read();
      y.template select<16, 1>(16 * c) = simd<float, 16>(z);
    });
    const float top = hmax<float>(simd<float, HEAD>(abs(y)));
    x.scale[i] = top / 127;
    simd<int8_t, HEAD> z = simd<int, HEAD>(rnde<float>(y * (127 / top)));
    each<HEAD / 32>([&](auto c) { x.q[c].template select<8, 1>(8 * i) = z.template bit_cast_view<u32>().template select<8, 1>(8 * c); });
  });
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

// The same with INT8 queries and keys. scale: of the keys
ESIMD_INLINE void weigh(Rounded& r, const int8_t* k, const Keys& x, int row, float scale, simd<float, 16> bias, Weights& w) {
  simd<int, 128> p[ROWS / 8];
  each<ROWS / 8>([&](auto u) { p[u] = 0; });
  simd<uint64_t, 64> y = across(k, x.rows, row, 0);
  each<HEAD / 32>([&](auto c) {
    simd<uint64_t, 64> next;
    if constexpr (c + 1 < HEAD / 32) next = across(k, x.rows, row, c * 32 + 32);
    else w.v = along(x.v, x.rows, row, 0);
    each<ROWS / 8>([&](auto u) {
      p[u] = xmx::dpas<8, 8, int, int, uint64_t, u32, S8, S8>(p[u], y, simd<u32, 64>(r.q[c].template select<64, 1>(64 * u)));
    });
    y = next;
  });
  simd<float, ROWS> f = r.scale * (scale * SCALE);
  each_row(w, [&](auto i, auto z) {
    simd<float, 16> logit = simd<int, 16>(p[i / 8].template select<16, 1>(16 * (i % 8)));
    z = exp(simd<float, 16>(logit * f.template replicate_w<16, 1>(i) + bias));
  });
}

ESIMD_INLINE void add_up(simd<float, ROWS>& sum, Weights& w) {
  each_row(w, [&](auto i, auto y) { sum[i] += reduce<float>(simd<float, 16>(y), std::plus<>()); });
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

// queries [heads, rows, HEAD] bf16; k, v [KV_HEADS, tokens, HEAD] INT8 and bf16, the keys without mean [KV_HEADS, HEAD] and with a scale
// [KV_HEADS, blocks]; near_k, near_v and bias
// from magi2_glance for the mean queries of [heads, groups], but bias less top [heads, groups]: this is taken off all logits; sinks
// [heads]: logits that go nowhere; gate [rows, heads]: for the result; blocks from `fixed` on are always computed; share: see above, in
// millionths -> out [rows, heads, HEAD] bf16, count [heads, teams]: how many blocks were computed
void magi2_attend(sycl::queue* q, const bf16* queries, const int8_t* k, const float* scales, const bf16* v, const bf16* near_k,
                  const bf16* near_v, const float* bias, const float* top, const float* mean, const float* sinks, const float* gate, bf16* out,
                  int* count, int heads, int rows, int tokens, int fixed, int share) {
  const int teams = (rows + TEAM * ROWS - 1) / (TEAM * ROWS), groups = (rows + GROUP - 1) / GROUP;
  const int blocks = (tokens + BLOCK - 1) / BLOCK, width = (blocks + 15) / 16 * 16;
  launch(q, size_t(heads) * teams, TEAM, [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
    slm_init<WISHES + 2 * TEAM * 4>();  // little: the cache gets the rest
    const int h = it.get_group(0) / teams, me = it.get_local_id(0), first = (it.get_group(0) % teams * TEAM + me) * ROWS;
    const int kv = h * KV_HEADS / heads, group = h * groups + first / GROUP;
    const Keys real{nullptr, v + size_t(kv) * tokens * HEAD, tokens};
    const int8_t* keys = k + size_t(kv) * tokens * HEAD;
    const Keys near{near_k + size_t(group) * blocks * HEAD, near_v + size_t(group) * blocks * HEAD, blocks};
    const float *near_bias = bias + size_t(group) * width, level = top[group];
    Rows r;
    r.sum = 0;
    simd<float, ROWS> sink = 0;
    each<HEAD / 16>([&](auto c) {
      r.q[c] = load_2d<u32, 8, ROWS>(reinterpret_cast<const u32*>(queries + size_t(h) * rows * HEAD), PITCH, rows - 1, PITCH, c * 8, first, CACHED);
      simd<float, 16> y = block_load<float, 16>(mean + kv * HEAD + c * 16, properties{alignment<4>});
      each<ROWS>([&](auto i) {
        simd<bf16, 16> x = r.q[c].template select<8, 1>(8 * i).template bit_cast_view<bf16>().read();
        sink[i] += reduce<float>(simd<float, 16>(simd<float, 16>(x) * y), std::plus<>());
      });
    });
    sink = exp(simd<float, ROWS>(sinks[h] - level - sink * SCALE));

    Weights w;
    simd<float, ROWS> limit = sink;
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
      const int window = from / 16, wishes = WISHES + window % 2 * TEAM * 4;
      slm_block_store<u32, 1>(wishes + me * 4, simd<u32, 1>(pack_mask(simd_mask<16>(hit != 0))));
      barrier();
      simd<u32, TEAM> all = slm_block_load<u32, TEAM>(wishes);
      u32 bits = 0;
      each<TEAM>([&](auto i) { bits |= u32(all[i]); });
      if (from + 16 > fixed) bits |= from >= fixed ? 0xFFFF : 0xFFFF & 0xFFFF << (fixed - from);
      if (from + 16 > blocks) bits &= 0xFFFF >> (from + 16 - blocks);
      if (me == 0) slm_block_store<u32, 1>(window * 4, simd<u32, 1>(bits));
      simd_mask<16> drop = unpack_mask<16>(bits);
      each_row(w, [&](auto, auto y) { y.merge(0.0f, drop); });
      take(r, near, from, w);
    }

    barrier();

    Rounded rounded;
    round(r, rounded);
    int done = 0, window = -1;
    u32 bits = 0;
    auto next = [&] {  // the next block to compute, or -1
      while (!bits) {
        if (++window * 16 >= blocks) return -1;
        bits = simd<u32, 1>(slm_block_load<u32, 1>(window * 4))[0];
      }
      const int b = window * 16 + int(fbl(bits));
      bits &= bits - 1;
      return b;
    };
    for (int b = next(), after; b >= 0; b = after, ++done) {
      after = next();
      const float scale = scales[size_t(kv) * blocks + b];
      each<BLOCK, 16>([&](auto j) {
        const int row = b * BLOCK + j;
        if constexpr (j + 16 < BLOCK) fetch(keys, real, row + 16, me);
        else if (after >= 0) fetch(keys, real, after * BLOCK, me);
        simd<float, 16> shift = -level;
        shift.merge(-1e30f, simd<int, 16>(row, 1) >= tokens);
        weigh(rounded, keys, real, row, scale, shift, w);
        take(r, real, row, w);
      });
    }
    if (me == 0) block_store<int, 1>(count + it.get_group(0), simd<int, 1>(done), properties{alignment<4>});

    simd<u32, ROWS> at(first, 1);
    simd<float, ROWS> f = gather<float, ROWS>(gate + h, simd<u32, ROWS>(at * heads * 4), simd_mask<ROWS>(at < u32(rows))) / (r.sum + sink);
    each<ROWS>([&](auto i) {
      if (first + i >= rows) return;
      each<HEAD / 16>([&](auto c) {
        simd<bf16, 16> z = simd<float, 16>(r.out[c][i / 8].template select<16, 1>(16 * (i % 8)) * f.template replicate_w<16, 1>(i));
        block_store<u32, 8>(reinterpret_cast<u32*>(out + (size_t(first + i) * heads + h) * HEAD + c * 16), z.template bit_cast_view<u32>().read(),
                            properties{alignment<4>});
      });
    });
  });
}
}
