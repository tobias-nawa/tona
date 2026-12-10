// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Normalization, activations, RoPE, and Transformer-XL relative positional encoding for native audio models.
#pragma once

#include <cstddef>
#include <cstdint>

namespace tona::models::audio::ops {

// LayerNorm over the last axis d for [rows, d] (weight and bias are optional, eps = 1e-5).
void layer_norm(const float* in, const float* weight, const float* bias, float* out, int rows, int d);

// RMSNorm over the last axis d for [rows, d] (weight is optional).
void rms_norm(const float* in, const float* weight, float* out, int rows, int d, float eps = 1e-5f);

// GroupNorm over [t_len, channels] with num_groups (GroupNorm(1) normalizes all channels per frame).
struct GroupNormArgs {
    const float* in = nullptr;
    const float* weight = nullptr;
    const float* bias = nullptr;
    float* out = nullptr;
    int t_len = 0;
    int channels = 0;
    int num_groups = 1;
    float eps = 1e-5f;
};
void group_norm(const GroupNormArgs& args);

void silu_inplace(float* x, size_t n, int n_threads = 1);
void gelu_erf_inplace(float* x, size_t n);
void relu_inplace(float* x, size_t n);

// GLU: input [rows, 2*d] -> output [rows, d], out[i] = a[i] * sigmoid(b[i]).
void glu(const float* in, float* out, int rows, int d, int n_threads = 1);

// SwiGLU: gate [n], up [n] -> out[i] = silu(gate[i]) * up[i].
void swiglu(const float* gate, const float* up, float* out, size_t n);

// NeoX-style rotary positional embedding on [seq_len, n_heads, head_dim] starting at pos_offset.
struct RopeNeoxArgs {
    float* x = nullptr;
    int seq_len = 0;
    int n_heads = 0;
    int head_dim = 0;
    int pos_offset = 0;
    float theta = 10000.0f;
};
void rope_neox_inplace(const RopeNeoxArgs& args);

// Transformer-XL / NeMo sinusoidal relative positional table [2*seq_len - 1, d_model]
// for relative positions [+(seq_len-1), ..., 0, ..., -(seq_len-1)].
void rel_pos_sinusoidal(int seq_len, int d_model, float* out);

// NeMo / Transformer-XL relative shift: maps raw BD [n_heads, seq_len, 2*seq_len - 1]
// to aligned scores [n_heads, seq_len, seq_len] where out[h, i, j] = in[h, i, (seq_len - 1) - i + j].
void rel_shift(const float* in, float* out, int n_heads, int seq_len);

}  // namespace tona::models::audio::ops
