// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host shape validation against HIP inkling::Forward and inkling::DSpark static kernel limits.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "backends/hip/kernels/matvec/matvec_types.h"
#include "models/inkling/inkling2_loop.h"

namespace tona::gpu::inkling {

constexpr uint32_t kInkMaxDim = 3072;       // k_depth_mix_batched: kMixThreads (768) * kMaxPer (4)
constexpr uint32_t kInkHeadDim = 128;       // k_attend_rel / k_attend_wave / k_attend_gqa_split / k_qkvr_fused
constexpr uint32_t kInkMaxTaps = 8;         // short_conv / decode_fused kMaxTaps
constexpr uint32_t kInkMaxRel = 32;         // attend.hip kMaxRel (__shared__ float rs[32])
constexpr uint32_t kInkMaxExperts = 128;    // k_group_experts (128 threads) and ExpertGroup[128]
constexpr uint32_t kInkMaxUsed = 32;        // k_route __shared__ int sel[32]
constexpr uint32_t kInkMaxRingBlocks = 12;  // forward.hip kRingLimit (blocks_ / bank_ per token)

constexpr int64_t kDsparkLayers = 3;
constexpr int64_t kDsparkTargets = 4;
constexpr int64_t kDsparkHeadDim = 128;  // dspark_kernels.hip kHd
constexpr int64_t kDsparkMaxBlock = 8;   // DSpark::kMaxBlock
constexpr int64_t kDsparkMaxSwa = std::numeric_limits<int32_t>::max() - kDsparkMaxBlock;
constexpr int64_t kDsparkMaxMarkovRank = 256;  // k_dspark_gru single 256-thread block
constexpr uint32_t kGgmlTypeBf16 = 30;         // GGML_TYPE_BF16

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
    uint32_t markov_w1_type = 0;
    int64_t vocab_real = 0;
};

inline void check_forward_attn_dims(const Inkling2Hparams& h) {
    if (h.n_layer == 0 || h.d == 0 || h.d > kInkMaxDim)
        throw std::runtime_error("HIP inkling: hidden dim outside [1, 3072]");
    if (h.vocab == 0 || h.vocab_real == 0 || h.vocab_real > h.vocab)
        throw std::runtime_error("HIP inkling: invalid vocabulary dimensions");
    if (h.n_head == 0 || h.n_head_kv == 0 || h.n_head % h.n_head_kv != 0)
        throw std::runtime_error("HIP inkling: invalid attention head counts");
    if (h.head_dim != kInkHeadDim) throw std::runtime_error("HIP inkling: head_dim must be 128");
    if (h.conv == 0 || h.conv > kInkMaxTaps) throw std::runtime_error("HIP inkling: conv taps outside [1, 8]");
    if (h.rel == 0 || h.rel > kInkMaxRel) throw std::runtime_error("HIP inkling: rel rank outside [1, 32]");
}

inline void check_forward_moe_loop_dims(const Inkling2Hparams& h) {
    if (h.n_expert == 0 || h.n_expert > kInkMaxExperts)
        throw std::runtime_error("HIP inkling: n_expert outside [1, 128]");
    if (h.n_used == 0 || h.n_used > kInkMaxUsed || h.n_used > h.n_expert)
        throw std::runtime_error("HIP inkling: n_used outside [1, min(32, n_expert)]");
    if (h.expert_ff == 0) throw std::runtime_error("HIP inkling: expert_ff must be positive");
    if (h.res_block == 0) throw std::runtime_error("HIP inkling: res_block must be positive");
    const uint32_t max_blocks = (h.n_layer + h.res_block - 1u) / h.res_block;
    if (max_blocks > kInkMaxRingBlocks) throw std::runtime_error("HIP inkling: residual block count exceeds 12");
    if (h.loop_count == 0 || h.loop_start > h.loop_end || h.loop_end > h.n_layer)
        throw std::runtime_error("HIP inkling: invalid loop schedule bounds");
}

inline void check_forward_shapes(const Inkling2Hparams& h) {
    check_forward_attn_dims(h);
    check_forward_moe_loop_dims(h);
}

// Float types supported by inkling::small_gemm at arbitrary positive row lengths (F32=0, F16=1, BF16=30).
inline constexpr bool inkling_small_gemm_type_ok(uint32_t type) { return type == 0 || type == 1 || type == 30; }

// Whether a matrix of (type, in) is supported by Forward::mv and Forward::mm without throwing on row alignment:
// F32/F16/BF16 use small_gemm for any positive row length; quantized types require a positive multiple of 32.
inline constexpr bool inkling_mat_aligned(uint32_t type, int64_t in) {
    if (in <= 0) return false;
    return inkling_small_gemm_type_ok(type) || quantize_q8_len_supported(in);
}

// Fast decode/verify MoE path (moe_fast) requires 32-aligned d and expert_ff for Q8 quantization and
// expert_mv/expert_mv_uniq-supported tensor types on every layer.
inline bool inkling_fast_moe_supported(int64_t d, int64_t expert_ff, const std::vector<uint32_t>& gate_up_types,
                                       const std::vector<uint32_t>& down_types) {
    if (!quantize_q8_len_supported(d) || !quantize_q8_len_supported(expert_ff)) return false;
    if (gate_up_types.empty() || gate_up_types.size() != down_types.size()) return false;
    for (size_t i = 0; i < gate_up_types.size(); i++) {
        if (!matvec_q8_batch_supported(gate_up_types[i]) || !matvec_q8_batch_supported(down_types[i])) return false;
    }
    return true;
}

// Validates DSpark dflash.target_layers: exact expected tap count (4), every visit index in [0, n_visits], and no
// duplicate tap indices (duplicates would leave a feature slice unpopulated in Forward::capture_feat).
inline void dspark_check_target_layers(const std::vector<int64_t>& taps, int64_t n_visits) {
    if (n_visits <= 0) throw std::runtime_error("DSpark: invalid target visit count");
    if (static_cast<int64_t>(taps.size()) != kDsparkTargets)
        throw std::runtime_error("DSpark: expected 4 target_layers");
    for (size_t i = 0; i < taps.size(); i++) {
        if (taps[i] < 0 || taps[i] > n_visits) throw std::runtime_error("DSpark: target_layers entry out of range");
        for (size_t j = i + 1; j < taps.size(); j++) {
            if (taps[i] == taps[j]) throw std::runtime_error("DSpark: duplicate entry in target_layers");
        }
    }
}

inline void check_dspark_attn(const DsparkShape& s) {
    if (s.nh <= 0 || s.nkv <= 0 || s.nh % s.nkv != 0 || s.nh > std::numeric_limits<int32_t>::max() / kDsparkHeadDim)
        throw std::runtime_error("DSpark: invalid head counts");
    if (s.hd != kDsparkHeadDim) throw std::runtime_error("DSpark: head_dim must be 128");
    if (s.swa <= 0 || s.swa > kDsparkMaxSwa)
        throw std::runtime_error("DSpark: sliding_window outside [1, INT32_MAX - 8]");
}

inline void check_dspark_backbone(const DsparkShape& s) {
    if (s.n_layer != kDsparkLayers || s.n_targets != kDsparkTargets)
        throw std::runtime_error("DSpark: expected 3 layers and 4 target_layers");
    if (s.d <= 0 || s.ff <= 0 || (s.d % 32) != 0 || (s.ff % 32) != 0)
        throw std::runtime_error("DSpark: d and ff must be positive multiples of 32");
    if (s.target_d > 0 && s.d != s.target_d) throw std::runtime_error("DSpark: hidden dim does not match target model");
    check_dspark_attn(s);
}

inline void check_dspark_markov(const DsparkShape& s) {
    if (s.markov_w1_type != kGgmlTypeBf16) throw std::runtime_error("DSpark: markov_w1.weight must be BF16 (type 30)");
    if (s.rank <= 0 || s.rank > kDsparkMaxMarkovRank || (s.rank % 32) != 0)
        throw std::runtime_error("DSpark: markov rank outside [32, 256] or not a multiple of 32");
    if (s.markov_w1_rows < s.vocab_real)
        throw std::runtime_error("DSpark: markov_w1.weight rows smaller than target vocab_real");
}

// Float matvec types supported by matvec() for markov_w2.weight and joint_proj.weight (matvec.hip launch_float).
inline bool dspark_float_matvec_type_ok(uint32_t type) {
    static constexpr uint32_t kTypes[] = {0, 1, 8, 12, 13, 14, 18, 20, 21, 22, 23, 30, 42};
    return std::find(std::begin(kTypes), std::end(kTypes), type) != std::end(kTypes);
}

// Matrix types supported by both matvec_q8_batch (nb <= 8) and gemm_q for DSpark layer projections.
inline bool dspark_layer_mat_type_ok(uint32_t type) {
    static constexpr uint32_t kTypes[] = {0, 1, 8, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 30, 42};
    return std::find(std::begin(kTypes), std::end(kTypes), type) != std::end(kTypes);
}

inline void check_dspark_shapes(const DsparkShape& s) {
    check_dspark_backbone(s);
    check_dspark_markov(s);
}

struct DsparkScratchLayout {
    size_t max_k = 0;
    size_t xh_elems = 0;
    size_t xq_bytes = 0;
    size_t xm_count = 0;
};

// Scratch sizing for DSpark F16/Q8 matvec and GEMM inputs across all projections (in = D, nh*hd, or FF).
inline DsparkScratchLayout dspark_scratch_layout(size_t d, size_t qd, size_t ff, size_t chunk, size_t max_block) {
    const size_t max_k = std::max({d, qd, ff});
    return {
        max_k,
        std::max(chunk * d, max_block * max_k),
        max_block * max_k,
        max_block * ((max_k + 31) / 32),
    };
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

}  // namespace tona::gpu::inkling
