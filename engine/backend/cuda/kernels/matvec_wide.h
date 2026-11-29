// Dense matvecs of NB = 2..8 rows (verify passes, drafter blocks) on the kernels that read the weights once for all
// rows: int8 Tensor Cores (NVFP4, Q8_0) or R rows per lane group (all quantized types, BF16/F16). All are
// bit-identical to the one-row kernels, so the choice per shape and width is free; it follows the times of
// test_cuda_matvec --bench on the RTX 3090 Ti (research/measurements/2026-11-29-cuda-drafter-kernels-3090ti.md).
// TONA_CUDA_WIDE_MV=0: the one-row kernels everywhere, also for the IQ2_XXS experts (speed comparisons).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

#include "backend/cuda/kernels/matvec_mma.h"
#include "backend/cuda/kernels/matvec_q8_rows.h"
#include "backend/cuda/kernels/matvec_rows.h"
#include "backend/env.h"

namespace tona::cuda::kern {

inline bool wide_mv_enabled() {
    static const bool on = env::integer("TONA_CUDA_WIDE_MV", 1) != 0;
    return on;
}

// f(std::integral_constant<int, nb>) for nb = 2..8
template <typename F>
inline void by_nb(int nb, F&& f) {
    switch (nb) {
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

// NVFP4: R rows per lane group up to 2 tokens (one weight read per R rows, no Tensor-Core padding to 8 columns), on the
// 18560-row SSM input up to 5; Tensor Cores above. With 2 and 4 tiles per block the Tensor Cores lead from 3 tokens on
// the 4096- and 12288-row matrices (test_cuda_matvec --bench, 4096x8192 at 4 tokens 610 against 478 GB/s) and from 6
// on the SSM input (545 against 470); at 18560 x 4096 and 3 tokens the rows stay ahead (688 against 577,
// research/measurements/2026-11-29-cuda-w20c-3090ti.md)
inline bool launch_wide_nvfp4(const MatvecArgs& a, cudaStream_t st) {
    if (a.k > 512 && (a.nb <= 2 || (a.nb <= 5 && a.out_rows >= 16384))) {
        if (a.nb == 2)
            launch_rows<40, 2>(a, st);
        else
            launch_rows<40, 4>(a, st);
        return true;
    }
    if (!mma::staged_usable<40>(a)) return false;
    mma::launch_staged<40>(a, st);
    return true;
}

// Q8_0: rows for short rows (k <= 1024: Tensor-Core tiles of 16 rows starve, 480 GB/s), for the LM head and up to
// 3 tokens; Tensor Cores for the 4096-wide projections from 4 tokens (640 to 710 against 470 to 630 GB/s)
inline bool launch_wide_q8_0(const MatvecArgs& a, cudaStream_t st) {
    const bool rows = a.k <= 1024 || a.out_rows >= 65536 || (a.nb <= 3 && a.out_rows >= 4096);
    if (rows || !mma::staged_usable<8>(a))
        launch_rows<8, 4>(a, st);
    else
        mma::launch_staged<8>(a, st);
    return true;
}

// IQ2_XXS: R = 4 has the better even widths, R = 2 the odd ones (register allocation)
inline bool launch_wide_iq2xxs(const MatvecArgs& a, cudaStream_t st) {
    if ((a.k & 255) != 0) return false;
    if (a.nb == 6 || a.nb == 8)
        launch_rows<16, 4>(a, st);
    else
        launch_rows<16, 2>(a, st);
    return true;
}

// BF16/F16: the one-row kernel is as fast up to 4 tokens on rows above 256
template <bool IsBf16>
inline bool launch_wide_f16(const MatvecArgs& a, cudaStream_t st) {
    if (!is_f16_v8_aligned(a) || (a.nb <= 4 && a.out_rows > 256)) return false;
    by_nb(a.nb, [&](auto n) { dispatch_f16_v8_rows<IsBf16, decltype(n)::value>(a, st); });
    return true;
}

// true: the matvec ran on a wide kernel
inline bool launch_matvec_wide(uint32_t type, const MatvecArgs& a, cudaStream_t st) {
    if (a.exp_ids || a.nb < 2 || a.nb > 8 || !wide_mv_enabled()) return false;
    switch (type) {
        case 40:
            return launch_wide_nvfp4(a, st);
        case 8:
            return launch_wide_q8_0(a, st);
        case 16:
            return launch_wide_iq2xxs(a, st);
        case 30:
            return launch_wide_f16<true>(a, st);
        case 1:
            return launch_wide_f16<false>(a, st);
        default:
            return false;
    }
}

}  // namespace tona::cuda::kern
