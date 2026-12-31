// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Elementwise, norm, conv1d, RoPE, KV-store, and routing types, device helpers, and host launch declarations
// (kernels/tu/ops.cu). All dynamic per-pass inputs (tokens, pos) are read from device-side StepParams so CUDA Graphs
// need zero re-capture.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "backends/cuda/kernels/dequant_elem.h"
#include "backends/cuda/kernels/kv_int8_dev.h"
#include "backends/cuda/kernels/mrope.h"

namespace tona::cuda::kern {

struct StepParams {
    int32_t tokens[8];
    int32_t pos;  // cache index of the first token
    int32_t nb;
    int32_t rope_delta;  // RoPE position minus cache index after an image (M-RoPE, core/image_rows.h); 0 for text only
};

struct EmbedArgs {
    const uint8_t* table;
    uint32_t type;
    int64_t row_bytes;
    int d;
    const StepParams* step;
    float* out;
    int nb;
};

struct RmsNormArgs {
    const float* x;
    const float* w;
    float* y;
    int d;
    float eps;
};

// Causal depthwise conv1d + SiLU over nb tokens sequentially per channel, updating conv_state [K-1, ch] in place.
// Executing b = 0..nb-1 per channel in registers is bit-identical to running nb separate passes of 1 token.
struct ConvSiluArgs {
    const float* qkv;
    const float* cw;
    float* conv_state;
    float* conv_out;
    int ch;
    int k_size;
    int nb;
};

// Per-head L2 norm on Q and K slices of conv_out matching ref_blocks.cpp: rms_norm(p, S, eps/S) * (1/sqrt(S)).
struct DnL2Args {
    float* conv_out;
    float* q_out;
    float* k_out;
    float* v_out;
    int k_dim;
    int v_dim;
    int k_heads;
    int head_dim;
    float eps;
};

struct AttnPrepArgs {
    const float* qfull;
    const float* k_in;
    const float* v_in;
    const float* q_norm;
    const float* k_norm;
    const double* inv_freq;  // [rope_dims / 2] (with YaRN multiplier baked in)
    const StepParams* step;
    float* q_out;
    float* gate_out;
    __half* kv_k;  // [max_ctx, n_kv, head_dim]; with kv_k_cold: the cells below kv_hot
    __half* kv_v;  // [max_ctx, n_kv, head_dim]
    int n_head;
    int n_kv;
    int head_dim;
    int rope_dims;
    float mscale;
    float eps;
    __half* kv_k_cold = nullptr;  // cells from kv_hot on, in mapped pinned host memory (kv_split.h)
    __half* kv_v_cold = nullptr;
    int64_t kv_hot = kKvAllHot;
    int kv_row8 = 0;  // bytes of an int8 row (kv_int8_dev.h): kv_k holds K and V of every head, kv_v is unused
    const int32_t* axes = nullptr;  // [nb][3] (t, h, w) of every token of an image prompt (M-RoPE); null: pos + delta
};

struct RouterArgs {
    const float* logits;
    int* exp_ids;
    float* exp_w;
    int* nan_rows;
    int n_expert;
    int n_used;
};

__device__ __forceinline__ float op_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float op_silu(float x) { return x / (1.0f + expf(-x)); }

void launch_embed(const EmbedArgs& a, cudaStream_t st);
void launch_rmsnorm(const RmsNormArgs& a, int nb, cudaStream_t st);
void launch_add_residual(float* r, const float* y, int n, cudaStream_t st);
void launch_dn_conv_silu(const ConvSiluArgs& a, cudaStream_t st);
void launch_dn_split_l2norm(const DnL2Args& a, int nb, cudaStream_t st);
void launch_attn_prep_q(const AttnPrepArgs& a, int nb, cudaStream_t st);
void launch_attn_prep_kv(const AttnPrepArgs& a, int nb, cudaStream_t st);
void launch_attn_gate(float* o, const float* gate, int n, cudaStream_t st);
void launch_silu_mul(const float* g, const float* u, float* o, int n, cudaStream_t st);
void launch_router_topk(const RouterArgs& a, int nb, cudaStream_t st);

}  // namespace tona::cuda::kern
