#!/bin/sh
# Compiles the kernels for the Arc B580 (no card needed) with icpx from Intel's oneAPI 2026.1. Usage: build.sh
# An ahead-of-time build ignores the kernels' own grf_size, so 256 registers are asked for here.
cd "$(dirname "$0")"
icpx -fsycl -std=c++20 -O3 -shared -fPIC -fsycl-device-code-split=per_kernel -fsycl-targets=spir64_gen \
  -Xs "-device bmg-g21 -options -ze-opt-large-register-file" experts.cpp attention.cpp linear.cpp streams.cpp -o libmagi2_experts.so
