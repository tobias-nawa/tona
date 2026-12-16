// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host shape validation against Metal inkling.metal static kernel limits (no ObjC/Metal headers).
#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "models/inkling/inkling2_loop.h"

namespace tona::metal::ink {

constexpr uint32_t kInkMaxDepthStates = 16;  // inkling_depth_mix threadgroup inv_rms[16], w[16]
constexpr uint32_t kInkMaxExperts = 1024;    // inkling_route_sig_norm threadgroup key[1024]
constexpr uint32_t kInkMaxUsed = 64;         // inkling_route_sig_norm threadgroup chosen[64]
constexpr uint32_t kInkMaxHeadDim = 256;     // inkling_attend register qv[8], acc[8] (8 * 32 lanes)
constexpr uint32_t kInkMaxRel = 32;          // 32-lane simdgroup relative bias dot (lane < P.rel)
constexpr uint32_t kInkMaxGqaGroup = 32;     // Metal 1024 threads/TG cap: 32 * (nh / nkv) <= 1024

inline void check_attn_dims(const Inkling2Hparams& h) {
    if (h.n_layer == 0 || h.d == 0 || h.conv == 0)
        throw std::runtime_error("Metal inkling2: zero layer, hidden, or conv dimension");
    if (h.vocab == 0 || h.vocab_real == 0 || h.vocab_real > h.vocab)
        throw std::runtime_error("Metal inkling2: invalid vocabulary dimensions");
    if (h.n_head == 0 || h.n_head_kv == 0 || h.n_head % h.n_head_kv != 0 || h.n_head / h.n_head_kv > kInkMaxGqaGroup)
        throw std::runtime_error("Metal inkling2: invalid attention head counts");
    if (h.head_dim == 0 || h.head_dim > kInkMaxHeadDim)
        throw std::runtime_error("Metal inkling2: head_dim exceeds kernel limit 256");
    if (h.rel == 0 || h.rel > kInkMaxRel) throw std::runtime_error("Metal inkling2: rel rank outside [1, 32]");
}

inline void check_moe_loop_dims(const Inkling2Hparams& h) {
    if (h.n_expert == 0 || h.n_expert > kInkMaxExperts)
        throw std::runtime_error("Metal inkling2: n_expert outside [1, 1024]");
    if (h.n_used == 0 || h.n_used > kInkMaxUsed || h.n_used > h.n_expert)
        throw std::runtime_error("Metal inkling2: n_used outside [1, min(64, n_expert)]");
    if (h.expert_ff == 0) throw std::runtime_error("Metal inkling2: expert_ff must be positive");
    if (h.res_block == 0) throw std::runtime_error("Metal inkling2: res_block must be positive");
    const uint32_t max_blocks = (h.n_layer + h.res_block - 1u) / h.res_block;
    if (max_blocks + 1u > kInkMaxDepthStates)
        throw std::runtime_error("Metal inkling2: depth attention state count exceeds 16");
    if (h.loop_count == 0 || h.loop_start > h.loop_end || h.loop_end > h.n_layer)
        throw std::runtime_error("Metal inkling2: invalid loop schedule bounds");
}

inline void check_shapes(const Inkling2Hparams& h) {
    check_attn_dims(h);
    check_moe_loop_dims(h);
}

constexpr int64_t kDsparkLayers = 3;
constexpr int64_t kDsparkTargets = 4;
constexpr int64_t kDsparkMaxBlock = 8;
constexpr int64_t kDsparkMaxSwa = std::numeric_limits<int32_t>::max() - kDsparkMaxBlock;
constexpr uint32_t kGgmlTypeF32 = 0;    // GGML_TYPE_F32
constexpr uint32_t kGgmlTypeBf16 = 30;  // GGML_TYPE_BF16

struct DsparkShape {
    int64_t n_layer = 0;
    int64_t n_targets = 0;
    int64_t d = 0;
    int64_t target_d = 0;
    int64_t ff = 0;
    int64_t nh = 0;
    int64_t nkv = 0;
    int64_t hd = 0;
    int64_t swa = 0;
    int64_t rank = 0;
    int64_t markov_w1_rows = 0;
    uint32_t markov_w1_type = UINT32_MAX;
    int64_t vocab_real = 0;
};

inline void check_dspark_attn(const DsparkShape& s) {
    if (s.nh <= 0 || s.nkv <= 0 || s.nh % s.nkv != 0 || s.nh / s.nkv > static_cast<int64_t>(kInkMaxGqaGroup))
        throw std::runtime_error("Metal DSpark: invalid attention head counts");
    if (s.hd <= 0 || s.hd > static_cast<int64_t>(kInkMaxHeadDim) || (s.hd % 2) != 0)
        throw std::runtime_error("Metal DSpark: head_dim must be even and in [2, 256]");
    if (s.swa <= 0 || s.swa > kDsparkMaxSwa)
        throw std::runtime_error("Metal DSpark: sliding_window outside [1, INT32_MAX - 8]");
}

inline void check_dspark_backbone(const DsparkShape& s) {
    if (s.n_layer != kDsparkLayers || s.n_targets != kDsparkTargets)
        throw std::runtime_error("Metal DSpark: expected 3 layers and 4 target_layers");
    if (s.d <= 0 || s.ff <= 0) throw std::runtime_error("Metal DSpark: non-positive hidden or FFN dimension");
    if (s.d != s.target_d) throw std::runtime_error("Metal DSpark: hidden dim does not match target model");
    check_dspark_attn(s);
}

inline void check_dspark_markov(const DsparkShape& s) {
    if (s.markov_w1_type != kGgmlTypeF32 && s.markov_w1_type != kGgmlTypeBf16)
        throw std::runtime_error("Metal DSpark: markov_w1.weight must be F32 (type 0) or BF16 (type 30)");
    if (s.rank <= 0) throw std::runtime_error("Metal DSpark: markov rank must be positive");
    if (s.markov_w1_rows < s.vocab_real)
        throw std::runtime_error("Metal DSpark: markov_w1.weight rows smaller than target vocab_real");
}

inline void check_dspark_shapes(const DsparkShape& s) {
    check_dspark_backbone(s);
    check_dspark_markov(s);
}

// Validate DSpark target_layers against the target visit schedule: tap indices 0..n_visits-1 capture visit outputs and
// n_visits captures the post-output-norm final hidden state. Every one of the 4 slices must be valid and distinct so
// dspark_ctx_mix never reads an unwritten feature slice.
inline void dspark_check_target_layers(const std::vector<int64_t>& taps, int64_t n_visits) {
    if (n_visits <= 0) throw std::runtime_error("Metal DSpark: target model has no visits");
    if (taps.empty() || static_cast<int64_t>(taps.size()) != kDsparkTargets)
        throw std::runtime_error("Metal DSpark: expected 4 target_layers");
    for (size_t i = 0; i < taps.size(); ++i) {
        const int64_t t = taps[i];
        if (t < 0 || t > n_visits) throw std::runtime_error("Metal DSpark: target_layers entry out of range");
        for (size_t j = 0; j < i; ++j) {
            if (taps[j] == t) throw std::runtime_error("Metal DSpark: duplicate target_layers entry");
        }
    }
}

struct DsparkInjectWindow {
    int off = 0;
    int count = 0;
    int64_t pos = 0;
};

// Trailing non-overlapping window for parallel SWA ring KV injection (avoids write-write races when n > ring).
inline DsparkInjectWindow dspark_inject_window(int n, int64_t pos0, int64_t ring) {
    if (ring > 0 && n > ring) {
        const int off = n - static_cast<int>(ring);
        return {off, static_cast<int>(ring), pos0 + off};
    }
    return {0, n, pos0};
}

}  // namespace tona::metal::ink
