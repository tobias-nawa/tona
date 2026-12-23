// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// HIP kernels for mistral3 (Ministral 3 14B Instruct): RMSNorm, NORM YaRN RoPE + Llama-4 query scaling + FP16 KV
// store, Split-K GQA FlashDecoding, causal GQA prefill attention, SwiGLU, and residual add.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

#include "backends/hip/kernels/kv8_store.h"
#include "backends/hip/kernels/matvec/matvec.h"

namespace tona::gpu::ministral3 {

constexpr int kM3AttnSplits = 32;

struct RopeKvArgs {
    float* q;                // [nt][nh][hd]
    float* k;                // [nt][nkv][hd]
    const float* v;          // [nt][nkv][hd]
    _Float16* kc;            // [max_ctx][nkv][hd]
    _Float16* vc;            // [max_ctx][nkv][hd]
    const double* inv_freq;  // [n_rot / 2]
    int nh, nkv, hd, n_rot, nt;
    int64_t pos0;
    int64_t orig_ctx;
    float temp_scale;
    const int64_t* pos_dev = nullptr;  // optional device-side pos0 for HIP graph replay
    // The int8 cache of the layer (kv_int8.h) instead of kc and vc: the rope kernel then leaves the rotated K in k, and
    // launch_kv8_write quantizes k and v into the rows
    uint8_t* kv8 = nullptr;
    Kv8Levels kv8_lv;                                 // 127 as shipped; the 4-bit probe sets it per layer (kv8_probe.h)
    tona::kv8::RowFormat kv8_fmt = tona::kv8::kInt8;  // bits of K and V in the rows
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
    const int64_t* pos_dev = nullptr;  // optional device-side pos0 for HIP graph replay
    int8_t* xq = nullptr;              // optional fused Q8 output [nh * hd]
    Q8Meta* xqm = nullptr;             // optional fused Q8 metadata [nh * hd / 32]
    const uint8_t* kv8 = nullptr;      // the quantized cache of the layer instead of kc and vc (kv_int8.h)
    tona::kv8::RowFormat kv8_fmt = tona::kv8::kInt8;  // bits of K and V in those rows
};

struct AddRmsNormQ8Args {
    float* x;          // [d]; if add != nullptr, updated in place: x += add
    const float* add;  // optional [d] residual delta
    const float* w;    // [d]
    float* y;          // optional [d] fp32 output
    int8_t* xq;        // [d] Q8 output
    Q8Meta* xqm;       // [d / 32] Q8 metadata
    int d;
    float eps;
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
    float* x;          // [nt][d]; if add != nullptr, updated in place: x += add
    const float* add;  // optional [nt][d] residual delta
    const float* w;    // [d]
    _Float16* y16;     // optional [nt][d]
    uint8_t* y8;       // optional [nt][d] E4M3 FP8
    float* scale;      // optional [nt] per-row FP8 scale
    int d, nt;
    float eps;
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
void launch_kv8_write(const RopeKvArgs& a, hipStream_t st);
void launch_attn_decode(const AttnArgs& a, hipStream_t st);
bool launch_attn_decode_gqa(const AttnArgs& a, hipStream_t st);
void launch_attn_prefill(const AttnArgs& a, hipStream_t st);
bool launch_attn_prefill_wmma(const AttnArgs& a, hipStream_t st);
void launch_swiglu(const float* g, const float* u, float* y, _Float16* y16, int64_t n, hipStream_t st);
void launch_swiglu_fp8(const SwiGluFp8Args& a, hipStream_t st);
void launch_swiglu_q8(const SwiGluQ8Args& a, hipStream_t st);
void launch_add(float* x, const float* y, int64_t n, hipStream_t st);

}  // namespace tona::gpu::ministral3
