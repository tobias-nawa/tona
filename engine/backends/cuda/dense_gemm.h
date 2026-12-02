// The dense matrices of the batched prefill (the Coder, Gemma and Nemotron-H engines) through the F16 tensor-core GEMM
// of kernels/ik_gemm.h: the quantised weights are decoded in the kernel, with no F16 copy of the matrix. The tile rows
// follow the token count (a tile taller than the tokens wastes its rows); the k loop is sequential, so the sum order of
// a row does not depend on the number of tokens or on the cut of a prompt (docs/use/prompt-cache.md).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "backends/cuda/kernels/f16_gemm.h"
#include "backends/cuda/kernels/ik_gemm.h"
#include "backends/cuda/kernels/prefill_ops.h"
#include "base/env.h"

namespace tona::cuda {

// y[n_tok][out_rows] = x[n_tok][k] * W^T in F32. False when the matrix is not one this kernel takes (type, or a k or
// out_rows its tiles do not cover): the caller keeps its other path.
struct DenseMat {
    uint32_t type;
    const uint8_t* w;
    int64_t row_bytes;
    int out_rows, k;
};

// Matrices of up to this many tokens decode their weights in the GEMM kernel (one tile of tokens decodes them once);
// taller ones decode to F16 first
constexpr int kDenseFusedMaxTokens = 64;

// The tall matrices can accumulate each 64-wide chunk in F16 (twice the tensor-core rate on GeForce) and add the chunk
// to an F32 sum in a fixed order. Off by default: the chunk sum overflows 65,504 on Nemotron-H (NaN in the prefill);
// TONA_CUDA_DENSE_ACC16=1 is an opt-in for models whose sums stay in range
// (research/measurements/2026-12-01-cublaslt-replacement.md).
inline bool dense_acc16() {
    static const bool on = env::integer("TONA_CUDA_DENSE_ACC16", 0) != 0;
    return on;
}

// scratch: room for out_rows * k halves (the F16 copy of the matrix for the tall case). True when handled.
inline bool dense_gemm(const DenseMat& m, const __half* x_f16, float* y_f32, int n_tok, cudaStream_t st,
                       __half* scratch) {
    if (m.k % kIkGemmBk != 0 || m.out_rows % 2 != 0 || n_tok <= 0) return false;
    IkGemmArgs a{};
    a.xh = x_f16, a.y = y_f32, a.exp_bytes = 0, a.k = m.k, a.out_rows = m.out_rows, a.x_div = 1, a.dense_n = n_tok;
    if (ik_gemm_supported(m.type) && n_tok <= kDenseFusedMaxTokens) {
        a.w = m.w, a.row_bytes = m.row_bytes;
        if (n_tok <= 32) return a.n_tasks = 1, ik_gemm_launch<32>(m.type, a, a.n_tasks, st);
        return a.n_tasks = 1, ik_gemm_launch<64>(m.type, a, a.n_tasks, st);
    }
    a.row_bytes = (int64_t)m.k * 2;
    if (m.type == 1) {  // F16 matrix: read in place
        a.w = m.w;
    } else {
        if (!scratch) return false;
        kern::launch_dequant_to_f16({m.type, m.w, scratch, m.row_bytes, m.out_rows, m.k}, st);
        a.w = reinterpret_cast<const uint8_t*>(scratch);
    }
    if (n_tok <= 32) return f16_gemm_launch<32, 64>(a, st), true;
    if (n_tok <= 64) return f16_gemm_launch<64, 64>(a, st), true;
    if (dense_acc16()) return f16_gemm_launch<128, 64, 2, 4, 4, true>(a, st), true;
    return f16_gemm_launch<128, 64, 2, 4, 4>(a, st), true;
}

}  // namespace tona::cuda
