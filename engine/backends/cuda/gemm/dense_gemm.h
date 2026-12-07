// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The dense matrices of the batched prefill (the Coder, Gemma and Nemotron-H engines) through the F16 tensor-core GEMM
// of kernels/ik_gemm.h: the quantised weights are decoded in the kernel, with no F16 copy of the matrix. The tile rows
// follow the token count (a tile taller than the tokens wastes its rows); the k loop is sequential, so the sum order of
// a row does not depend on the number of tokens or on the cut of a prompt (docs/use/prompt-cache.md).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>

#include "backends/cuda/kernels/f16_gemm.h"
#include "backends/cuda/kernels/fp8_gemm.h"
#include "backends/cuda/kernels/ik_gemm.h"
#include "backends/cuda/kernels/prefill_ops.h"
#include "base/env.h"

namespace tona::cuda {

// y[n_tok][out_rows] = x[n_tok][k] * W^T in F32, for any weight type and shape.
struct DenseMat {
    uint32_t type;
    const uint8_t* w;
    int64_t row_bytes;
    int out_rows, k;
};

// Matrices of up to this many tokens decode their weights in the GEMM kernel (one tile of tokens decodes them once);
// taller ones decode to F16 first
constexpr int kDenseFusedMaxTokens = 64;

// Streams that run expert GEMMs side by side, each with its own slice of the scratch buffers
constexpr int kExpertStreams = 4;

// The tall matrices can accumulate each 64-wide chunk in F16 (twice the tensor-core rate on GeForce) and add the chunk
// to an F32 sum in a fixed order. Off by default: the chunk sum overflows 65,504 on Nemotron-H (NaN in the prefill);
// TONA_CUDA_DENSE_ACC16=1 is an opt-in for models whose sums stay in range
// (research/measurements/2026-12-01-cublaslt-replacement.md).
inline bool dense_acc16() {
    static const bool on = env::integer("TONA_CUDA_DENSE_ACC16", 0) != 0;
    return on;
}

// Ada/Blackwell (sm_89+) FP8 E4M3 tensor-core GEMM with F32 accumulation (2x GeForce FP16-F32 rate, no FP16
// overflow). TONA_CUDA_FP8=0 forces FP16-F32 for Rule 3 NLL verification.
inline bool dense_fp8_enabled() {
    static const bool on = []() {
        if (env::integer("TONA_CUDA_FP8", 1) == 0) return false;
        int dev = 0, maj = 0, min = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
        if (cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) return false;
        return (maj > 8) || (maj == 8 && min >= 9);
    }();
    return on;
}

// A matrix that already holds F16 values (an expert decoded to its scratch slice)
inline DenseMat f16_mat(const __half* w, int out_rows, int k) {
    return {1, reinterpret_cast<const uint8_t*>(w), static_cast<int64_t>(k) * 2, out_rows, k};
}

// One thread per output element, F32 sum: for a k that is no multiple of 8 (the tile kernel copies 16-byte pieces).
static __global__ void k_dense_plain(const __half* x, const __half* w, float* y, int n_tok, int out_rows, int k) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<int64_t>(n_tok) * out_rows) return;
    const int t = static_cast<int>(i / out_rows), r = static_cast<int>(i % out_rows);
    float s = 0.f;
    for (int c = 0; c < k; ++c)
        s += __half2float(x[static_cast<int64_t>(t) * k + c]) * __half2float(w[static_cast<int64_t>(r) * k + c]);
    y[i] = s;
}

// The tile follows the token count: a tile taller than the tokens wastes its rows
inline void launch_f16_tile(const IkGemmArgs& a, int n_tok, cudaStream_t st) {
    if (n_tok <= 32)
        f16_gemm_launch<32, 64>(a, st);
    else if (n_tok <= 64)
        f16_gemm_launch<64, 64>(a, st);
    else if (dense_acc16())
        f16_gemm_launch<128, 64, 2, 4, 4, true>(a, st);
    else
        f16_gemm_launch<128, 64, 2, 4, 4>(a, st);
}

// scratch: room for out_rows * k halves (the F16 copy of the matrix for any quantised type; not used for an F16
// matrix). Every token count takes the same dequant and sequential-K GEMM path so prompt cuts stay bit-identical.
// A null scratch on a small quantised matrix (e.g. LM head NLL slices) falls back to fused sequential-K ik_gemm.
inline void dense_gemm(const DenseMat& m, const __half* x_f16, float* y_f32, int n_tok, cudaStream_t st,
                       __half* scratch) {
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

struct DenseFp8Scratch {
    __half* ptr = nullptr;
    size_t bytes = 0;
    int max_tok = 0;
};

// Cut-invariant FP8 tensor-core dense GEMM on sm_89+ (falls back to dense_gemm on Ampere or odd shapes).
// Carves w8, x8, sw, sx inside `sc.ptr` (`sc.bytes`) when it fits for any chunk up to `sc.max_tok`.
inline void dense_gemm_fp8(const DenseMat& m, const __half* x_f16, float* y_f32, int n_tok, cudaStream_t st,
                           const DenseFp8Scratch& sc) {
    if (n_tok <= 0 || m.out_rows <= 0 || m.k <= 0) return;
    if (dense_fp8_enabled() && sc.ptr && m.k >= 512 && (m.k % 32) == 0 && m.k <= 24576 && m.out_rows >= 512) {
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
