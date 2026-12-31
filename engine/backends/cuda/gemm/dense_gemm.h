// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The dense matrices of the batched prefill (the Coder, Gemma and Nemotron-H engines) through the F16 tensor-core GEMM
// of kernels/ik_gemm.h: the quantised weights are decoded in the kernel, with no F16 copy of the matrix. The tile rows
// follow the token count (a tile taller than the tokens wastes its rows); the k loop is sequential, so the sum order of
// a row does not depend on the number of tokens or on the cut of a prompt (docs/use/prompt-cache.md).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "base/env.h"

namespace tona::cuda {

// y[n_tok][out_rows] = x[n_tok][k] * W^T in F32, for any weight type and shape.
struct DenseMat {
    uint32_t type;
    const uint8_t* w;
    int64_t row_bytes;
    int out_rows, k;
};

struct DenseFp8Scratch {
    __half* ptr = nullptr;
    size_t bytes = 0;
    int max_tok = 0;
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

// scratch: room for out_rows * k halves (the F16 copy of the matrix for any quantised type; not used for an F16
// matrix). Every token count takes the same dequant and sequential-K GEMM path so prompt cuts stay bit-identical.
// A null scratch on a small quantised matrix (e.g. LM head NLL slices) falls back to fused sequential-K ik_gemm.
void dense_gemm(const DenseMat& m, const __half* x_f16, float* y_f32, int n_tok, cudaStream_t st, __half* scratch);

// Cut-invariant FP8 tensor-core dense GEMM on sm_89+ (falls back to dense_gemm on Ampere or odd shapes).
// Carves w8, x8, sw, sx inside `sc.ptr` (`sc.bytes`) when it fits for any chunk up to `sc.max_tok`.
void dense_gemm_fp8(const DenseMat& m, const __half* x_f16, float* y_f32, int n_tok, cudaStream_t st,
                    const DenseFp8Scratch& sc);

}  // namespace tona::cuda
