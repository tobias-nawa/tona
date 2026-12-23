// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Device buffers of Inkling-2-Mini that the VRAM planners (vram_plan.h and the CUDA counterpart) subtract before the
// cache: pure functions of the attention and MoE shape, so that the backends, the setup and the tests use one formula.
#pragma once

#include <algorithm>
#include <cstdint>

namespace tona::inkling {

// The numbers of the hyperparameters that the buffers depend on
struct BufferShape {
    int64_t d = 0;              // embedding width (2304)
    int64_t n_head = 0;         // 24
    int64_t n_head_kv = 0;      // 8
    int64_t head_dim = 0;       // 128
    int64_t expert_ff = 0;      // 1152
    int64_t gate_rank = 0;      // 64
    int64_t n_used = 0;         // experts per token (8)
    int64_t conv = 0;           // taps of the short convolutions (4)
    int64_t window = 0;         // window of the local layers (1024)
    int64_t vocab = 0;          // rows of the output head (201,024)
    int64_t visits = 0;         // layer visits of one token (48)
    int64_t global_visits = 0;  // of them with global attention (8)
};

// HIP: work buffers of a chunk of `chunk_w` tokens, the local rings of the KV, the convolution histories and the logits
// (backends/hip/runtime/inkling/decode.hip Forward::fixed_bytes)
inline int64_t hip_fixed_buffer_bytes(const BufferShape& s, int chunk_w) {
    const int64_t kv = s.n_head_kv * s.head_dim, T = chunk_w;
    const int64_t local = s.visits - s.global_visits;
    const int64_t max_in = std::max({2 * s.d, s.n_head * s.head_dim, s.expert_ff, s.gate_rank});
    const int64_t chunk = T * 4 * (60 * s.d + s.n_used * (2 * s.d + 3 * s.expert_ff) + 3 * max_in / 2);
    return local * (s.window + T) * kv * 4 + s.visits * (s.conv - 1) * (2 * kv + 2 * s.d) * 8 + chunk + s.vocab * 4;
}

// CUDA: the state outside the global caches for passes of `pass` tokens, twice (backends/cuda/models/inkling2/
// ik_backend.cu ik_state_bytes), and the scratch of the workspace
inline int64_t cuda_state_bytes(const BufferShape& s, int pass) {
    const int64_t kv = s.n_head_kv * s.head_dim, hist = s.conv - 1;
    const int64_t local = s.visits - s.global_visits;
    return s.visits * hist * (2 * kv + 2 * s.d) * 4 + local * (s.window + pass) * kv * 2 * 2;
}

// DSpark drafter on the device, split like the main model's cache: a fixed part (weights, the rings of the
// sliding-window layers, scratch) and the bytes of its one global layer per context position (K and V in F16). The
// planner charges the per-position part with the context it plans, not with the context that was asked for
// (backends/hip/runtime/inkling/dspark.hip DSpark::fixed_bytes and kv_bytes_per_position)
inline int64_t dspark_fixed_bytes(int64_t weight_bytes, int64_t n_head_kv, int64_t key_length, int64_t window,
                                  int64_t max_block) {
    return weight_bytes + 2 * (window + max_block) * n_head_kv * key_length * 4 + (32ll << 20);
}

inline int64_t dspark_bytes_per_position(int64_t n_head_kv, int64_t key_length) { return n_head_kv * key_length * 4; }

inline int64_t dspark_estimate_bytes(int64_t weight_bytes, int64_t n_head_kv, int64_t key_length, int64_t window,
                                     int64_t max_block, int64_t max_ctx) {
    return dspark_fixed_bytes(weight_bytes, n_head_kv, key_length, window, max_block) +
           max_ctx * dspark_bytes_per_position(n_head_kv, key_length);
}

}  // namespace tona::inkling
