// What the kernels share.
#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <array>
#include <cstdint>

using namespace sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;
using u32 = uint32_t;
namespace xmx = sycl::ext::intel::esimd::xmx;

// f(0), f(STEP), ... below N with constant arguments: a register index must be known when the kernel is compiled
template <int N, int STEP = 1, class F>
ESIMD_INLINE void each(F f) {
  [&]<int... I>(std::integer_sequence<int, I...>) { (f(std::integral_constant<int, I * STEP>{}), ...); }
  (std::make_integer_sequence<int, N / STEP>{});
}

template <class F>
struct Big {  // a kernel with 256 registers per thread
  F f;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { f(it); }
  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
  }
};
template <class F>
void launch(sycl::queue* q, size_t groups, int threads, F f) {
  q->parallel_for(sycl::nd_range<1>(groups * threads, threads), Big<F>{f});
}
