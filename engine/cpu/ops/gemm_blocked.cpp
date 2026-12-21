// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "cpu/ops/gemm_blocked.h"

#include <cstdint>
#include <stdexcept>

#ifdef TONA_CPU_OPS_DOT_AVX512
#include "cpu/ops/gemm_dot_avx512.h"
#endif

namespace tona::cpu::ops {

namespace {

#ifdef TONA_CPU_OPS_DOT_AVX512
// Enough rows to reuse a converted weight block (two 6-row tiles)
bool use_blocked(int64_t m) { return m >= 2 * int64_t{6} && detail::dot_avx512_available(); }

template <class Args>
detail::DotArgs common(const Args& args) {
    detail::DotArgs d;
    d.a = args.a;
    d.bias = args.bias;
    d.out = args.out;
    d.m = args.m;
    d.k = args.k;
    d.n = args.n;
    d.n_threads = args.n_threads;
    d.accumulate = args.accumulate;
    return d;
}
#endif

}  // namespace

void gemm_f16_blocked(const GemmF16Args& args) {
#ifdef TONA_CPU_OPS_DOT_AVX512
    if (!args.a || !args.w || !args.out) throw std::invalid_argument("gemm_f16_blocked: null pointer");
    if (args.m == 0 || args.n == 0) return;
    if (use_blocked(args.m)) {
        auto d = common(args);
        d.w16 = args.w;
        detail::gemm_dot_avx512(d);
        return;
    }
#endif
    gemm_f16(args);
}

void gemm_f32_blocked(const GemmF32Args& args) {
#ifdef TONA_CPU_OPS_DOT_AVX512
    if (!args.a || !args.w || !args.out) throw std::invalid_argument("gemm_f32_blocked: null pointer");
    if (args.m == 0 || args.n == 0) return;
    if (use_blocked(args.m)) {
        auto d = common(args);
        d.w32 = args.w;
        detail::gemm_dot_avx512(d);
        return;
    }
#endif
    gemm_f32(args);
}

}  // namespace tona::cpu::ops
