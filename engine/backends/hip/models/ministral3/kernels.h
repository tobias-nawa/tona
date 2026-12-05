// HIP kernels for mistral3 (Ministral 3 14B Instruct): RMSNorm, fused add+RMSNorm+Q8, NORM YaRN RoPE + Llama-4 query
// scaling + FP16 KV store, GQA-4 vectorized FlashDecoding with fused Q8 output, tiled LDS FlashAttention-2 prefill,
// SwiGLU (+ fused Q8), and residual add.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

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
    const int64_t* pos_dev;  // optional device scalar for HIP graph decode (overrides pos0)
    int nh, nkv, hd, n_rot, nt;
    int64_t pos0;
    int64_t orig_ctx;
    float temp_scale;
};

struct AttnArgs {
    const float* q;          // [nt][nh][hd]
    const _Float16* kc;      // [max_ctx][nkv][hd]
    const _Float16* vc;      // [max_ctx][nkv][hd]
    float* part_o;           // [nh][splits][hd]
    float* part_m;           // [nh][splits]
    float* part_s;           // [nh][splits]
    float* out;              // [nt][nh][hd]
    _Float16* out16;         // optional [nt][nh][hd] f16 copy for wide prefill
    int8_t* out_q8;          // optional [nh * hd] int8 quantized copy for decode
    Q8Meta* out_meta;        // optional [nh * hd / 32] metadata for decode
    const int64_t* pos_dev;  // optional device scalar for HIP graph decode (overrides pos0)
    int nh, nkv, hd, nt, splits;
    int64_t pos0;  // starting sequence position of q[0]
};

struct RmsNormArgs {
    const float* x;
    const float* w;
    float* y;
    _Float16* y16;
    int d, nt;
    float eps;
};

struct FuseNormQ8Args {
    float* x;            // in/out residual (updated in place when add_y != nullptr)
    const float* add_y;  // optional residual delta to add before RMSNorm
    const float* w;      // norm weights [d]
    float* y;            // optional float normalized output [d]
    int8_t* xq;          // quantized int8 output [d]
    Q8Meta* xm;          // quantized metadata [d / 32]
    int d;
    float eps;
};

void launch_rmsnorm(const RmsNormArgs& a, hipStream_t st);
void launch_rmsnorm_q8(const FuseNormQ8Args& a, hipStream_t st);
void launch_rope_kv(const RopeKvArgs& a, hipStream_t st);
void launch_attn_decode(const AttnArgs& a, hipStream_t st);
void launch_attn_prefill(const AttnArgs& a, hipStream_t st);
void launch_swiglu(const float* g, const float* u, float* y, _Float16* y16, int64_t n, hipStream_t st);
void launch_swiglu_q8(const float* g, const float* u, float* y, Q8Vec q8, int64_t n, hipStream_t st);
void launch_swiglu_gu_wide(const float* gu, float* y, _Float16* y16, int nt, int ff, hipStream_t st);
void launch_add(float* x, const float* y, int64_t n, hipStream_t st);

}  // namespace tona::gpu::ministral3
