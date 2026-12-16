// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host shape validation against HIP mistral3 static kernel limits.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>

#include "backends/hip/kernels/matvec/matvec_types.h"
#include "models/ministral3/ministral3.h"

namespace tona::gpu::ministral3 {

constexpr uint32_t kMaxHeadDim = 128;  // k_m3_attn_decode_s1 / k_m3_attn_prefill LDS qs[128] and 128 threads
constexpr uint32_t kMaxRopeDim = 256;  // k_m3_rope_kv_shared LDS cs[128], sn[128] (half = n_rot / 2)

inline void m3_check_alignment(const Mistral3Hparams& h) {
    const int64_t qd = static_cast<int64_t>(h.n_head) * static_cast<int64_t>(h.head_dim);
    if (!quantize_q8_len_supported(h.d) || !quantize_q8_len_supported(h.d_ff) || !quantize_q8_len_supported(qd))
        throw std::runtime_error("HIP mistral3: d, d_ff, and n_head * head_dim must be positive multiples of 32");
}

inline void m3_check_shapes(const Mistral3Hparams& h) {
    if (h.n_layer == 0 || h.d == 0 || h.d_ff == 0 || h.vocab == 0)
        throw std::runtime_error("HIP mistral3: zero model dimension");
    if (h.n_head == 0 || h.n_head_kv == 0 || h.n_head % h.n_head_kv != 0)
        throw std::runtime_error("HIP mistral3: invalid attention head counts");
    if (h.head_dim == 0 || h.head_dim > kMaxHeadDim || (h.head_dim % 2) != 0)
        throw std::runtime_error("HIP mistral3: head_dim must be even and in [2, 128]");
    if (h.n_rot > kMaxRopeDim || h.n_rot > h.head_dim || (h.n_rot % 2) != 0)
        throw std::runtime_error("HIP mistral3: invalid RoPE n_rot (must be even, <= head_dim, <= 256)");
    m3_check_alignment(h);
}

}  // namespace tona::gpu::ministral3
