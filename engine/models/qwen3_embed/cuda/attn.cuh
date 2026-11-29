// Causal attention of the embedder: every token attends to the tokens before it in its own sequence. head_dim 128.
#pragma once

#include "models/qwen3_embed/cuda/util.cuh"

namespace tona::qwen3_embed::cu {

constexpr int kAttnHeadDim = 128;

// out [t][n_head * 128]; one warp per (token, head), each lane holds 4 of the 128 dimensions. Online softmax over the
// keys of the sequence; seq0[t] is the row of the first token of the sequence of token t. Query head h reads KV head
// h / (n_head / n_kv).
__global__ void k_attention(const float* q, const float* k, const float* v, const int32_t* seq0, float* out, int n_tokens,
                            int n_head, int n_kv, float scale) {
    const int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (gw >= n_tokens * n_head) return;
    const int t = gw / n_head, h = gw % n_head, kvh = h / (n_head / n_kv);
    const size_t qd = (size_t)n_head * kAttnHeadDim, kd = (size_t)n_kv * kAttnHeadDim;
    const float4 qv = *(const float4*)(q + t * qd + h * kAttnHeadDim + lane * 4);
    float m = -INFINITY, l = 0.0f;
    float4 acc = make_float4(0, 0, 0, 0);
    for (int j = seq0[t]; j <= t; j++) {
        const float4 kk = *(const float4*)(k + j * kd + kvh * kAttnHeadDim + lane * 4);
        float s = qv.x * kk.x + qv.y * kk.y + qv.z * kk.z + qv.w * kk.w;
        s = warp_sum(s) * scale;
        const float mn = fmaxf(m, s), corr = expf(m - mn), p = expf(s - mn);
        const float4 vv = *(const float4*)(v + j * kd + kvh * kAttnHeadDim + lane * 4);
        l = l * corr + p;
        acc.x = acc.x * corr + p * vv.x, acc.y = acc.y * corr + p * vv.y;
        acc.z = acc.z * corr + p * vv.z, acc.w = acc.w * corr + p * vv.w;
        m = mn;
    }
    const float inv = 1.0f / l;
    *(float4*)(out + t * qd + h * kAttnHeadDim + lane * 4) = make_float4(acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv);
}

}  // namespace tona::qwen3_embed::cu
