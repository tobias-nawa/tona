// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Sparse-cell GQA attention argument type and host launch declarations (kernels/tu/q4_qsa_attn.cu).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "backends/cuda/kernels/attn.h"
#include "backends/cuda/kernels/kv_int8_dev.h"
#include "backends/cuda/kernels/ops.h"

namespace tona::cuda::kern {

struct QsaSparseAttnArgs {
    const float* q;        // [nb, n_head, HD]
    const __half* kv_k;    // [max_ctx, n_kv, HD]; with kv_k_cold: the cells below kv_hot
    const __half* kv_v;    // [max_ctx, n_kv, HD]
    const int32_t* cells;  // [nb, max_cells]
    const int32_t* n_cells;
    const StepParams* step;
    float* part_o;   // [nb, n_head, splits, HD] (nullptr for single-block prefill)
    float* part_ml;  // [nb, n_head, splits, 2]
    float* out;      // [nb, n_head, HD]
    int n_head;
    int n_kv;
    int head_dim;
    int max_cells;
    int blk;
    int top_k;
    int splits = qsa_splits();
    const __half* kv_k_cold = nullptr;  // cells from kv_hot on, in mapped pinned host memory (kv_split.h)
    const __half* kv_v_cold = nullptr;
    int64_t kv_hot = kKvAllHot;
    int kv_row8 = 0;  // bytes of an int8 row (kv_int8_dev.h); 0: F16 tensors kv_k and kv_v
};

void launch_qsa_sparse_split_256(const QsaSparseAttnArgs& a, int nb, cudaStream_t st);
void launch_qsa_sparse_prefill_256(const QsaSparseAttnArgs& a, int nb, cudaStream_t st);
void launch_qsa_sparse_gen(const QsaSparseAttnArgs& a, int nb, cudaStream_t st);

}  // namespace tona::cuda::kern
