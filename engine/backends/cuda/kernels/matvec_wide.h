// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Dense matvecs of NB = 2..8 rows (verify passes, drafter blocks) on the kernels that read the weights once for all
// rows: int8 Tensor Cores (NVFP4, Q8_0) or R rows per lane group (all quantized types, BF16/F16). All are
// bit-identical to the one-row kernels, so the choice per shape and width is free; it follows the times of
// test_cuda_matvec --bench on the RTX 3090 Ti (research/measurements/2026-11-29-cuda-drafter-kernels-3090ti.md).
// TONA_CUDA_WIDE_MV=0: the one-row kernels everywhere, also for the IQ2_XXS experts (speed comparisons).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

#include "backends/cuda/kernels/matvec_mma.h"
#include "backends/cuda/kernels/matvec_q8_rows.h"
#include "backends/cuda/kernels/matvec_rows.h"
#include "base/env.h"

namespace tona::cuda::kern {

inline bool wide_mv_enabled() {
    static const bool on = env::integer("TONA_CUDA_WIDE_MV", 1) != 0;
    return on;
}

// f(std::integral_constant<int, nb>) for nb = 1..8
template <typename F>
inline void by_nb(int nb, F&& f) {
    switch (nb) {
        case 1:
            return f(std::integral_constant<int, 1>{});
        case 2:
            return f(std::integral_constant<int, 2>{});
        case 3:
            return f(std::integral_constant<int, 3>{});
        case 4:
            return f(std::integral_constant<int, 4>{});
        case 5:
            return f(std::integral_constant<int, 5>{});
        case 6:
            return f(std::integral_constant<int, 6>{});
        case 7:
            return f(std::integral_constant<int, 7>{});
        default:
            return f(std::integral_constant<int, 8>{});
    }
}

template <uint32_t T, int R>
inline void launch_rows(const MatvecArgs& a, cudaStream_t st) {
    by_nb(a.nb, [&](auto n) { dispatch_q8_rows<T, decltype(n)::value, R>(a, st); });
}

// NVFP4: R rows per lane group (one weight read per R rows, no Tensor-Core padding to 8 columns). For out_rows >= 8192
// (Bolt ssm_in 18560x4096 and Q/K/V 12288x4096), multi-row beats staged MMA up to nb = 8; smaller out_rows <= 4096
// keep one-row at nb = 1 and staged MMA at nb = 5..8.
inline bool launch_wide_nvfp4(const MatvecArgs& a, cudaStream_t st) {
    if (a.nb < 2) return false;
    if (a.k > 512) {
        if (a.nb == 2 || (a.nb == 8 && a.out_rows >= 8192)) {
            launch_rows<40, 2>(a, st);
            return true;
        }
        if (a.nb <= 4 || (a.nb <= 7 && a.out_rows >= 8192)) {
            launch_rows<40, 4>(a, st);
            return true;
        }
    }
    if (!mma::staged_usable<40>(a)) return false;
    mma::launch_staged<40>(a, st);
    return true;
}

// Q8_0: rows for short rows (k <= 1024), LM head, and out_rows >= 4096 (beats staged MMA by +76%..+133% on sm_89);
// Tensor Cores for tall-narrow projections (out_rows < 4096, k > 1024) at nb >= 2.
inline bool launch_wide_q8_0(const MatvecArgs& a, cudaStream_t st) {
    if (a.nb < 2) return false;
    if (a.k <= 1024 || a.out_rows >= 65536) {
        launch_rows<8, 4>(a, st);
        return true;
    }
    if (a.out_rows >= 4096) {
        if (a.nb <= 6)
            launch_rows<8, 2>(a, st);
        else
            launch_rows<8, 4>(a, st);
        return true;
    }
    if (!mma::staged_usable<8>(a)) {
        launch_rows<8, 4>(a, st);
        return true;
    }
    mma::launch_staged<8>(a, st);
    return true;
}

// IQ2_XXS / IQ2_XS: SMEM-staged grid + R rows per lane group for nb = 2..8 (nb == 1 keeps 2 rows/warp for 128-SM fill)
template <uint32_t T>
inline bool launch_wide_iq2(const MatvecArgs& a, cudaStream_t st) {
    if (a.nb < 2 || (a.k & 255) != 0) return false;
    if (a.nb == 6 || a.nb == 8)
        launch_rows<T, 4>(a, st);
    else
        launch_rows<T, 2>(a, st);
    return true;
}

// BF16/F16: vectorized multi-token kernel reads weights once for nb = 2..8
template <bool IsBf16>
inline bool launch_wide_f16(const MatvecArgs& a, cudaStream_t st) {
    if (a.nb < 2 || !is_f16_v8_aligned(a)) return false;
    by_nb(a.nb, [&](auto n) { dispatch_f16_v8_rows<IsBf16, decltype(n)::value>(a, st); });
    return true;
}

// true: the matvec ran on a wide or multi-row kernel
inline bool launch_matvec_wide(uint32_t type, const MatvecArgs& a, cudaStream_t st) {
    if (a.exp_ids || a.nb < 2 || a.nb > 8 || !wide_mv_enabled()) return false;
    switch (type) {
        case 40:
            return launch_wide_nvfp4(a, st);
        case 8:
            return launch_wide_q8_0(a, st);
        case 16:
            return launch_wide_iq2<16>(a, st);
        case 17:
            return launch_wide_iq2<17>(a, st);
        case 30:
            return launch_wide_f16<true>(a, st);
        case 1:
            return launch_wide_f16<false>(a, st);
        default:
            return false;
    }
}

}  // namespace tona::cuda::kern
