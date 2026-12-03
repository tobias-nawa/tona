// HIP kernels for mistral3 (Ministral 3 14B Instruct): RMSNorm, NORM YaRN RoPE + Llama-4 query scaling + FP16 KV
// store, Split-K GQA FlashDecoding, causal GQA prefill attention, SwiGLU, and residual add.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace tona::gpu::ministral3 {

constexpr int kM3AttnSplits = 16;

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
};

struct AttnArgs {
    const float* q;      // [nt][nh][hd]
    const _Float16* kc;  // [max_ctx][nkv][hd]
    const _Float16* vc;  // [max_ctx][nkv][hd]
    float* part_o;       // [nh][splits][hd]
    float* part_m;       // [nh][splits]
    float* part_s;       // [nh][splits]
    float* out;          // [nt][nh][hd]
    _Float16* out16;     // optional [nt][nh][hd] f16 copy for wide prefill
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

void launch_rmsnorm(const RmsNormArgs& a, hipStream_t st);
void launch_rope_kv(const RopeKvArgs& a, hipStream_t st);
void launch_attn_decode(const AttnArgs& a, hipStream_t st);
void launch_attn_prefill(const AttnArgs& a, hipStream_t st);
void launch_swiglu(const float* g, const float* u, float* y, _Float16* y16, int64_t n, hipStream_t st);
void launch_add(float* x, const float* y, int64_t n, hipStream_t st);

}  // namespace tona::gpu::ministral3
