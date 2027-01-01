// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host shape validation against CUDA IkForward static kernel limits (no CUDA headers).
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "backends/cuda/kernels/inkling/ik_gemm_check.h"
#include "models/inkling/inkling2_loop.h"

namespace tona::cuda {

constexpr uint32_t kIkShapeMaxDim = 2304;     // ik_mix.h kIkMixPer (72) * 32 lanes
constexpr uint32_t kIkShapeHeadDim = 128;     // ik_attn.h 128-thread clip / part / merge kernels
constexpr uint32_t kIkShapeMaxTaps = 8;       // ik_conv.h kIkMaxTaps
constexpr uint32_t kIkShapeMaxStates = 9;     // ik_mix.h kIkMaxStates (n_blocks + 1 <= 9)
constexpr uint32_t kIkShapeMaxRel = 32;       // ik_attn.h __shared__ float rsh[32]
constexpr uint32_t kIkShapeMaxExperts = 128;  // ik_moe.h kIkMaxExperts
constexpr uint32_t kIkShapeMaxUsed = 8;       // ik_moe.h kIkMaxUsed
constexpr size_t kIkShapeDraftTaps = 4;       // ik_draft_ops.h kIkDraftTaps
constexpr int kIkDsparkRingPad = 16;          // L.ring = L.swa + 16 in IkDrafter::load_layers (2 * BMAX headroom)
constexpr uint64_t kIkDsparkMaxSwa = static_cast<uint64_t>(std::numeric_limits<int32_t>::max() - kIkDsparkRingPad);

inline void ik_check_attn_dims(const Inkling2Hparams& h) {
    if (h.n_layer == 0 || h.d == 0 || h.d > kIkShapeMaxDim)
        throw std::runtime_error("CUDA inkling2: hidden dim outside [1, 2304]");
    if (h.vocab == 0 || h.vocab_real == 0 || h.vocab_real > h.vocab)
        throw std::runtime_error("CUDA inkling2: invalid vocabulary dimensions");
    if (h.n_head == 0 || h.n_head_kv == 0 || h.n_head % h.n_head_kv != 0)
        throw std::runtime_error("CUDA inkling2: invalid attention head counts");
    if (h.head_dim != kIkShapeHeadDim) throw std::runtime_error("CUDA inkling2: head_dim must be 128");
    if (h.conv == 0 || h.conv > kIkShapeMaxTaps) throw std::runtime_error("CUDA inkling2: conv taps outside [1, 8]");
    if (h.rel == 0 || h.rel > kIkShapeMaxRel) throw std::runtime_error("CUDA inkling2: rel rank outside [1, 32]");
}

inline void ik_check_moe_loop_dims(const Inkling2Hparams& h) {
    if (h.n_expert == 0 || h.n_expert > kIkShapeMaxExperts)
        throw std::runtime_error("CUDA inkling2: n_expert outside [1, 128]");
    if (h.n_used == 0 || h.n_used > kIkShapeMaxUsed || h.n_used > h.n_expert)
        throw std::runtime_error("CUDA inkling2: n_used outside [1, min(8, n_expert)]");
    if (h.expert_ff == 0 || (h.expert_ff % 32) != 0)
        throw std::runtime_error("CUDA inkling2: expert_ff must be a positive multiple of 32");
    if (h.res_block == 0) throw std::runtime_error("CUDA inkling2: res_block must be positive");
    const uint32_t max_blocks = (h.n_layer + h.res_block - 1u) / h.res_block;
    if (max_blocks + 1u > kIkShapeMaxStates)
        throw std::runtime_error("CUDA inkling2: depth attention state count exceeds 9");
    if (h.loop_count == 0 || h.loop_start > h.loop_end || h.loop_end > h.n_layer)
        throw std::runtime_error("CUDA inkling2: invalid loop schedule bounds");
}

inline void ik_check_shapes(const Inkling2Hparams& h) {
    ik_check_attn_dims(h);
    ik_check_moe_loop_dims(h);
}

// Validate DSpark sliding_window from GGUF uint64 before narrowing to int and computing L.ring = L.swa + 16.
inline int ik_check_dspark_swa(uint64_t swa_u64, bool swa_enabled = false) {
    if (swa_u64 > kIkDsparkMaxSwa)
        throw std::runtime_error("CUDA inkling2 DSpark: sliding_window exceeds INT32_MAX - 16");
    if (swa_enabled && swa_u64 == 0)
        throw std::runtime_error("CUDA inkling2 DSpark: sliding_window must be positive when SWA pattern is enabled");
    return static_cast<int>(swa_u64);
}

// Validate DSpark dflash.target_layers: exact tap count, each tap in [0, n_visits], and no duplicates.
inline void ik_check_target_layers(const std::vector<int64_t>& taps, uint32_t n_visits,
                                   size_t expected_taps = kIkShapeDraftTaps) {
    if (n_visits == 0) throw std::runtime_error("CUDA inkling2 DSpark: target model has no visits");
    if (taps.empty() || (expected_taps > 0 && taps.size() != expected_taps))
        throw std::runtime_error("CUDA inkling2 DSpark: invalid dflash.target_layers count");
    const int64_t max_tap = static_cast<int64_t>(n_visits);
    for (size_t i = 0; i < taps.size(); ++i) {
        if (taps[i] < 0 || taps[i] > max_tap)
            throw std::runtime_error("CUDA inkling2 DSpark: dflash.target_layers entry out of [0, n_visits]");
        for (size_t j = 0; j < i; ++j) {
            if (taps[j] == taps[i])
                throw std::runtime_error("CUDA inkling2 DSpark: duplicate entry in dflash.target_layers");
        }
    }
}

}  // namespace tona::cuda
