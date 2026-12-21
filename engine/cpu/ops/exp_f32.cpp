// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "cpu/ops/exp_f32.h"

#include <cmath>

#ifdef TONA_CPU_OPS_DOT_AVX512
#include "cpu/ops/gemm_dot_avx512.h"
#endif

namespace tona::cpu::ops {

void exp_inplace(float* x, int64_t n) {
#ifdef TONA_CPU_OPS_DOT_AVX512
    if (detail::dot_avx512_available()) {
        detail::exp_avx512(x, n);
        return;
    }
#endif
    for (int64_t i = 0; i < n; ++i) x[i] = std::exp(x[i]);
}

}  // namespace tona::cpu::ops
