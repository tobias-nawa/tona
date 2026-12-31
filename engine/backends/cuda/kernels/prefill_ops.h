// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Batched prefill kernel argument types and host launch declarations (kernels/tu/prefill_ops.cu, prefill_dequant.cu).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "backends/cuda/kernels/kv_split.h"

namespace tona::cuda::kern {

struct ConvSiluArgs;
struct DeltaNetArgs;

struct DeqF16Args {
    uint32_t type = 0;
    const uint8_t* w = nullptr;
    __half* out = nullptr;
    int64_t row_bytes = 0;
    int out_rows = 0;
    int k = 0;
};

struct EmbedBatchArgs {
    const uint8_t* table;
    uint32_t type;
    int64_t row_bytes;
    int d;
    const int32_t* toks;
    int n;
    float* out;
};

struct RmsNormF16Args {
    const float* x;
    const float* w;
    __half* y_f16;
    float* y_f32;
    int d;
    float eps;
};

struct DnNormGateArgs {
    float* out;
    const float* z;
    const float* nw;
    int v_heads;
    int head_dim;
    float eps;
    bool use_sigmoid = false;
};

struct AttnPrefillArgs {
    const float* q;      // [T, n_head, HD]
    const __half* kv_k;  // [max_ctx, n_kv, HD]
    const __half* kv_v;  // [max_ctx, n_kv, HD]
    float* out;          // [T, n_head, HD]
    int n_head;
    int n_kv;
    int head_dim;
    int pos0;
    int n_tok;
    const __half* kv_k_cold = nullptr;  // cells from kv_hot on, in mapped pinned host memory (kv_split.h)
    const __half* kv_v_cold = nullptr;
    int64_t kv_hot = kKvAllHot;
    int kv_row8 = 0;  // bytes of an int8 row (kv_int8_dev.h); 0: F16 tensors kv_k and kv_v
};

struct MoeScatterArgs {
    const float* exp_out;
    const int32_t* tok_idx;
    const float* tok_w;
    int64_t* acc;
    int d;
    int n_tok;
};

struct MoePrefillFinishArgs {
    float* r;
    const int64_t* moe_acc;
    const float* sh_down;
    const float* sh_gate_inp;
    const float* xn_f32;
    int d;
};

struct MtpInBatchArgs {
    const uint8_t* emb_table;
    uint32_t emb_type;
    int64_t emb_row_bytes;
    const float* enorm;
    const float* hnorm;
    const float* d_H;
    const float* h0;
    const int32_t* toks;
    float* tmp_f32;   // [nt, d] staging for embedded token
    __half* out_f16;  // [nt, 2 * d]
    int d;
    int nt;
    float eps;
};

void launch_dequant_to_f16(const DeqF16Args& a, cudaStream_t st);
void launch_embed_batch(const EmbedBatchArgs& a, cudaStream_t st);
void launch_rmsnorm_to_f16(const RmsNormF16Args& a, int n_tok, cudaStream_t st);
void launch_f32_to_f16(const float* x, __half* y, int n, cudaStream_t st);
void launch_silu_mul_to_f16(const float* g, const float* u, __half* out, int n, cudaStream_t st);
void launch_dn_conv_silu_batch(const ConvSiluArgs& a, cudaStream_t st);
void launch_dn_conv_save_state(const ConvSiluArgs& a, cudaStream_t st);
void launch_deltanet_prefill_128_fast(const DeltaNetArgs& a, cudaStream_t st);
void launch_dn_norm_gate_batch(const DnNormGateArgs& a, int n_tok, cudaStream_t st);
void launch_gqa_prefill_256(const AttnPrefillArgs& a, cudaStream_t st);
void launch_moe_gather_f16(const __half* src, const int32_t* tok_idx, __half* dst, int d, int n_tok, cudaStream_t st);
void launch_moe_scatter_add(const MoeScatterArgs& a, cudaStream_t st);
void launch_moe_scatter_add_atomic(const MoeScatterArgs& a, cudaStream_t st);
void launch_moe_prefill_finish(const MoePrefillFinishArgs& a, int n_tok, cudaStream_t st);
void launch_mtp_in_batch(const MtpInBatchArgs& a, cudaStream_t st);

}  // namespace tona::cuda::kern
