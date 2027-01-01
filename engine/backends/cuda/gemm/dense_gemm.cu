// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Dense tensor-core GEMM dispatch for batched prefill (dense_gemm.h). Compiled once into its own TU so callers of
// dense_gemm.h do not recompile f16_gemm, fp8_gemm, ik_gemm, or prefill_ops kernels.
#include <stdexcept>

#include "backends/cuda/gemm/dense_gemm.h"
#include "backends/cuda/kernels/f16_gemm.h"
#include "backends/cuda/kernels/fp8_gemm.h"
#include "backends/cuda/kernels/ik_gemm.h"
#include "backends/cuda/kernels/prefill_ops.h"

namespace tona::cuda {

namespace {

// One thread per output element, F32 sum: for a k that is no multiple of 8 (the tile kernel copies 16-byte pieces).
__global__ void k_dense_plain(const __half* x, const __half* w, float* y, int n_tok, int out_rows, int k) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<int64_t>(n_tok) * out_rows) return;
    const int t = static_cast<int>(i / out_rows), r = static_cast<int>(i % out_rows);
    float s = 0.f;
    for (int c = 0; c < k; ++c)
        s += __half2float(x[static_cast<int64_t>(t) * k + c]) * __half2float(w[static_cast<int64_t>(r) * k + c]);
    y[i] = s;
}

// The tile follows the token count: a tile taller than the tokens wastes its rows
void launch_f16_tile(const IkGemmArgs& a, int n_tok, cudaStream_t st) {
    if (n_tok <= 32)
        f16_gemm_launch<32, 64>(a, st);
    else if (n_tok <= 64)
        f16_gemm_launch<64, 64>(a, st);
    else if (dense_acc16())
        f16_gemm_launch<128, 64, 2, 4, 4, true>(a, st);
    else
        f16_gemm_launch<128, 64, 2, 4, 4>(a, st);
}

}  // namespace

void dense_gemm(const DenseMat& m, const __half* x_f16, float* y_f32, int n_tok, cudaStream_t st, __half* scratch) {
    if (n_tok <= 0 || m.out_rows <= 0 || m.k <= 0) return;
    IkGemmArgs a{};
    a.xh = x_f16, a.y = y_f32, a.exp_bytes = 0, a.k = m.k, a.out_rows = m.out_rows, a.x_div = 1, a.dense_n = n_tok;
    if (!scratch && m.type != 1 && ik_gemm_supported(m.type) && n_tok <= kDenseFusedMaxTokens && m.k % kIkGemmBk == 0 &&
        m.out_rows % 2 == 0) {
        a.w = m.w, a.row_bytes = m.row_bytes, a.n_tasks = 1;
        ik_gemm_launch<64>(m.type, a, a.n_tasks, st);
        return;
    }
    a.row_bytes = static_cast<int64_t>(m.k) * 2;
    if (m.type == 1) {  // F16 matrix: read in place
        a.w = m.w, a.row_bytes = m.row_bytes;
    } else {
        if (!scratch) throw std::logic_error("dense_gemm: a quantised matrix needs scratch");
        kern::launch_dequant_to_f16({m.type, m.w, scratch, m.row_bytes, m.out_rows, m.k}, st);
        a.w = reinterpret_cast<const uint8_t*>(scratch);
    }
    if (m.k % 8 != 0 || a.row_bytes % 16 != 0) {
        const int64_t n = static_cast<int64_t>(n_tok) * m.out_rows;
        k_dense_plain<<<static_cast<int>((n + 255) / 256), 256, 0, st>>>(x_f16, reinterpret_cast<const __half*>(a.w),
                                                                         y_f32, n_tok, m.out_rows, m.k);
    } else {
        launch_f16_tile(a, n_tok, st);
    }
}

void dense_gemm_fp8(const DenseMat& m, const __half* x_f16, float* y_f32, int n_tok, cudaStream_t st,
                    const DenseFp8Scratch& sc) {
    if (n_tok <= 0 || m.out_rows <= 0 || m.k <= 0) return;
    if (dense_fp8_enabled() && sc.ptr && m.k >= 512 && fp8_dequant_k_valid(m.k) && m.out_rows >= 512) {
        auto al256 = [](size_t v) { return (v + 255) & ~size_t{255}; };
        const size_t need = al256(static_cast<size_t>(m.out_rows) * m.k) +
                            al256(static_cast<size_t>(sc.max_tok) * m.k) +
                            al256(static_cast<size_t>(m.out_rows) * sizeof(float)) +
                            al256(static_cast<size_t>(sc.max_tok) * sizeof(float));
        if (need <= sc.bytes) {
            uint8_t* base = reinterpret_cast<uint8_t*>(sc.ptr);
            size_t off = 0;
            uint8_t* w8 = base + off;
            off += al256(static_cast<size_t>(m.out_rows) * m.k);
            uint8_t* x8 = base + off;
            off += al256(static_cast<size_t>(sc.max_tok) * m.k);
            float* sw = reinterpret_cast<float*>(base + off);
            off += al256(static_cast<size_t>(m.out_rows) * sizeof(float));
            float* sx = reinterpret_cast<float*>(base + off);
            if (launch_dequant_to_fp8({m.type, m.w, w8, sw, m.row_bytes, m.out_rows, m.k}, st)) {
                launch_f16_to_fp8_rows(x_f16, x8, sx, n_tok, m.k, st);
                launch_fp8_gemm({x8, sx, w8, sw, y_f32, n_tok, m.out_rows, m.k}, st);
                return;
            }
        }
    }
    dense_gemm(m, x_f16, y_f32, n_tok, st, sc.ptr);
}

}  // namespace tona::cuda
