// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// HIP kernels for Granite Docling V2 (500M and 2B): RMSNorm with muP residual multiplier, NeoX split-half 1D RoPE +
// FP16 KV store, Split-K GQA FlashDecoding (hd=64 and hd=128) with attention_multiplier, causal GQA prefill attention,
// SwiGLU, DeepStack visual residual injection, and logits scaling.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

#include "backends/hip/kernels/matvec/matvec.h"

namespace tona::gpu::granite_docling {

struct RopeKvArgs {
    float* q;                // [nt][nh][hd]
    float* k;                // [nt][nkv][hd]
    const float* v;          // [nt][nkv][hd]
    _Float16* kc;            // [max_ctx][nkv][hd]
    _Float16* vc;            // [max_ctx][nkv][hd]
    const double* inv_freq;  // [n_rot / 2]
    int nh, nkv, hd, n_rot, nt;
    int64_t pos0;
    const int64_t* pos_dev = nullptr;  // optional device-side pos0 for HIP graph replay
};

struct AttnArgs {
    const float* q;      // [nt][nh][hd]
    const _Float16* kc;  // [max_ctx][nkv][hd]
    const _Float16* vc;  // [max_ctx][nkv][hd]
    float* part_o;       // [nh][splits][hd]
    float* part_m;       // [nh][splits]
    float* part_s;       // [nh][splits]
    float* out;          // [nt][nh][hd] (optional when xq is set)
    _Float16* out16;     // optional [nt][nh][hd] f16 copy for wide prefill
    int nh, nkv, hd, nt, splits;
    int64_t pos0;                      // starting sequence position of q[0]
    float attn_scale;                  // Granite muP attention_multiplier (e.g. 1/64 or 1/128)
    const int64_t* pos_dev = nullptr;  // optional device-side pos0 for HIP graph replay
    int8_t* xq = nullptr;              // optional fused Q8 output [nh * hd]
    Q8Meta* xqm = nullptr;             // optional fused Q8 metadata [nh * hd / 32]
};

struct AddRmsNormQ8Args {
    float* x;          // [d]; if add != nullptr, updated in place: x += add * residual_scale
    const float* add;  // optional [d] residual delta
    const float* w;    // [d]
    float* y;          // optional [d] fp32 output
    int8_t* xq;        // [d] Q8 output
    Q8Meta* xqm;       // [d / 32] Q8 metadata
    int d;
    float eps;
    float residual_scale;  // Granite muP residual_multiplier
};

struct SwiGluQ8Args {
    const float* g;  // [ff]
    const float* u;  // [ff]
    float* y;        // optional [ff] fp32 output
    int8_t* xq;      // [ff] Q8 output
    Q8Meta* xqm;     // [ff / 32] Q8 metadata
    int ff;
};

struct RmsNormArgs {
    const float* x;
    const float* w;
    float* y;
    _Float16* y16;
    int d, nt;
    float eps;
};

struct AddRmsNormFp8Args {
    float* x;          // [nt][d]; if add != nullptr, updated in place: x += add * residual_scale
    const float* add;  // optional [nt][d] residual delta
    const float* w;    // [d]
    _Float16* y16;     // optional [nt][d]
    uint8_t* y8;       // optional [nt][d] E4M3 FP8
    float* scale;      // optional [nt] per-row FP8 scale
    int d, nt;
    float eps;
    float residual_scale;  // Granite muP residual_multiplier
};

struct SwiGluFp8Args {
    const float* g;  // [nt][ff]
    const float* u;  // [nt][ff]
    _Float16* y16;   // optional [nt][ff]
    uint8_t* y8;     // optional [nt][ff] E4M3 FP8
    float* scale;    // optional [nt] per-row FP8 scale
    int nt, ff;
};

void launch_rmsnorm(const RmsNormArgs& a, hipStream_t st);
void launch_add_rmsnorm_fp8(const AddRmsNormFp8Args& a, hipStream_t st);
void launch_add_rmsnorm_q8(const AddRmsNormQ8Args& a, hipStream_t st);
void launch_rope_kv(const RopeKvArgs& a, hipStream_t st);
void launch_attn_decode(const AttnArgs& a, hipStream_t st);
bool launch_attn_decode_gqa(const AttnArgs& a, hipStream_t st);
void launch_attn_prefill(const AttnArgs& a, hipStream_t st);
bool launch_attn_prefill_fast(const AttnArgs& a, hipStream_t st);
void launch_swiglu(const float* g, const float* u, float* y, _Float16* y16, int64_t n, hipStream_t st);
void launch_swiglu_fp8(const SwiGluFp8Args& a, hipStream_t st);
void launch_swiglu_q8(const SwiGluQ8Args& a, hipStream_t st);
void launch_scaled_add(float* x, const float* y, float scale, int64_t n, hipStream_t st);
void launch_scale(float* x, float scale, int64_t n, hipStream_t st);
void launch_deepstack_add(float* x, const float* ds, const int32_t* img_slot, int nt, int d, hipStream_t st);

}  // namespace tona::gpu::granite_docling
