// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Scaled dot-product attention primitives (bidirectional, RelPos, causal GQA, cross-attention) with F32 accumulation.
#pragma once

#include <vector>

namespace tona::models::audio::ops {

struct SdpaScratch {
    std::vector<float> scores;
};

struct RelPosScratch {
    std::vector<float> kh;
    std::vector<float> vh;
    std::vector<float> ph;
    std::vector<float> qu;
    std::vector<float> qv;
    std::vector<float> scores;
};

struct SdpaArgs {
    const float* q = nullptr;  // [t_q, n_heads, head_dim]
    const float* k = nullptr;  // [t_kv, n_kv_heads, head_dim]
    const float* v = nullptr;  // [t_kv, n_kv_heads, head_dim]
    float* out = nullptr;      // [t_q, n_heads, head_dim]
    int t_q = 0;
    int t_kv = 0;
    int n_heads = 0;
    int n_kv_heads = 0;
    int head_dim = 0;
    int causal_offset = 0;  // query i attends to keys j <= causal_offset + i in causal mode
    int n_threads = 1;
    std::vector<SdpaScratch>* scratch = nullptr;  // optional per-worker reusable scratch
};

struct RelPosSdpaArgs {
    const float* q = nullptr;           // [t_len, n_heads * head_dim]
    const float* k = nullptr;           // [t_len, n_heads * head_dim]
    const float* v = nullptr;           // [t_len, n_heads * head_dim]
    const float* p = nullptr;           // [2*t_len - 1, n_heads * head_dim]
    const float* pos_bias_u = nullptr;  // [n_heads, head_dim]
    const float* pos_bias_v = nullptr;  // [n_heads, head_dim]
    float* out = nullptr;               // [t_len, n_heads * head_dim]
    int t_len = 0;
    int n_heads = 0;
    int head_dim = 0;
    int n_threads = 1;
    std::vector<RelPosScratch>* scratch = nullptr;  // optional per-worker reusable scratch
};

void sdpa_bidirectional(const SdpaArgs& args);
void sdpa_relpos(const RelPosSdpaArgs& args);
void sdpa_causal_gqa(const SdpaArgs& args);
void sdpa_cross(const SdpaArgs& args);

}  // namespace tona::models::audio::ops
