// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host-side validation and Q8 scratch sizing helpers for the CUDA Nemotron-H (Bolt) DFlash/LiLiCorr drafter.
// No CUDA runtime headers so it compiles and is unit-tested under ctest -L unit even with -DTONA_BACKEND_CUDA=OFF.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include "backends/cuda/prefill/prefill_scratch.h"
#include "gguf/gguf.h"
#include "models/nemotron_h/ref/lilicorr.h"

namespace tona::cuda {

constexpr int kNhDraftHeadDim = 128;
constexpr int kNhDraftMaxRows = 8;
constexpr int kNhDraftMaxLayers = 256;
constexpr int64_t kLilicorrMaxTopK = 16;   // lc_topk.h kMaxTopK
constexpr int64_t kLilicorrMaxNodes = 64;  // lc_ops.h static node scratch limit
// Static shared memory of k_dr_attn (draft_ops.h): red[32] (128 B) + part[8][32] float4 (4096 B) = 4224 B.
constexpr size_t kNhDraftAttnStaticSmemBytes = size_t{32} * sizeof(float) + size_t{8} * 32 * 4 * sizeof(float);
// Default per-block shared memory limit on all CUDA SMs without cudaFuncSetAttribute (CUDA C++ Programming Guide).
constexpr size_t kCudaDefaultMaxSmemBytes = 49152;

// VRAM the planner sets aside for the drafter before it exists: its tensors, the features of the last kNhDrafterWindow
// positions of every tap that a prefill injects, and scratch, logits and rings
constexpr size_t kNhDrafterWindow = 1024;
constexpr size_t kNhDrafterScratch = size_t{96} << 20;
// The estimate carries slack and the base reserve already holds a cushion: with the full estimate the 24 GB card fell
// from all 496 expert slots to 240 although the drafter fits (research/measurements/2026-11-29-cuda-lilicorr-3090ti.md)
constexpr size_t kNhDrafterSlack = size_t{192} << 20;

inline size_t nh_drafter_estimate(size_t tensor_bytes, size_t taps, size_t d) {
    return tensor_bytes + kNhDrafterWindow * taps * d * sizeof(float) + kNhDrafterScratch;
}

// What the start reserves for the drafter in every plan
inline size_t nh_drafter_reserve(size_t estimate) {
    return estimate > kNhDrafterSlack ? estimate - kNhDrafterSlack : 0;
}

struct NhDrafterHparams {
    uint64_t d = 0;
    uint64_t nh = 0;
    uint64_t nkv = 0;
    uint64_t hd = 0;
    uint64_t ff = 0;
    uint64_t n_layer = 0;
    uint64_t group = 0;
    uint64_t conv_kernel = 0;
    uint64_t swa = 0;
    uint64_t block_size = 0;
    size_t n_taps = 0;
    uint64_t target_d = 0;
    bool has_lilicorr = false;
    bool has_markov_context = false;
};

// Reads an optional GGUF boolean flag; non-boolean nonzero values fail closed as true.
inline bool nh_drafter_bool_flag(const Gguf& g, const std::string& key) {
    const auto it = g.kv().find(key);
    if (it == g.kv().end()) return false;
    const auto& v = it->second.v;
    if (const auto* b = std::get_if<bool>(&v)) return *b;
    if (const auto* u = std::get_if<uint64_t>(&v)) return *u != 0;
    if (const auto* i = std::get_if<int64_t>(&v)) return *i != 0;
    return true;
}

inline NhDrafterHparams read_nh_drafter_hparams(const Gguf& g, size_t n_taps, int64_t target_d) {
    NhDrafterHparams hp;
    hp.has_markov_context = nh_drafter_bool_flag(g, "dflash.has_markov_context");
    hp.has_lilicorr = g.has("lilicorr.candidate_topk") && g.get_uint("lilicorr.candidate_topk") > 0;
    hp.d = g.get_uint("dflash.embedding_length");
    hp.nh = g.get_uint("dflash.attention.head_count");
    hp.nkv = g.get_uint("dflash.attention.head_count_kv");
    hp.hd = g.get_uint("dflash.attention.key_length");
    hp.ff = g.get_uint("dflash.feed_forward_length");
    hp.n_layer = g.get_uint("dflash.block_count");
    hp.group = g.has("dflash.conv_group_size") ? g.get_uint("dflash.conv_group_size") : 0;
    hp.conv_kernel = g.has("dflash.conv_kernel_size") ? g.get_uint("dflash.conv_kernel_size") : 0;
    hp.swa = g.has("dflash.attention.sliding_window") ? g.get_uint("dflash.attention.sliding_window") : 0;
    hp.block_size = g.has("dflash.block_size") ? g.get_uint("dflash.block_size") : 8;
    hp.n_taps = n_taps;
    hp.target_d = target_d > 0 ? static_cast<uint64_t>(target_d) : 0;
    return hp;
}

// Worst-case input dimension k quantized into xq_/meta_ across all NhDrafter matvecs:
// fc [taps * d, d], ffn_down [ff, d], attn_output [nh * kHd, d], and d-wide projections.
inline size_t nh_drafter_max_q8_k(size_t taps, size_t d, size_t ff, size_t nh, size_t hd = kNhDraftHeadDim) {
    constexpr const char* kCtx = "CUDA nemotron_h drafter";
    const size_t fc_k = checked_mul_size(taps, d, kCtx);
    const size_t o_k = checked_mul_size(nh, hd, kCtx);
    return std::max({fc_k, ff, o_k, d});
}

// Number of Q8Meta 32-element blocks for `rows` vectors of width `max_k`, rounded up with overflow checks.
inline size_t nh_drafter_q8_meta_count(size_t rows, size_t max_k) {
    constexpr const char* kCtx = "CUDA nemotron_h drafter";
    const size_t blocks = checked_add_size(max_k, size_t{31}, kCtx) / 32;
    return checked_mul_size(rows, blocks, kCtx);
}

// Total per-block shared memory required by k_dr_attn for ring = swa + 2 * kNhDraftMaxRows.
inline size_t nh_drafter_attn_smem_bytes(uint64_t swa) {
    constexpr const char* kCtx = "CUDA nemotron_h drafter";
    if (swa > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("CUDA drafter: sliding_window exceeds 32-bit range");
    }
    const size_t ring =
        checked_add_size(static_cast<size_t>(swa), size_t{2} * static_cast<size_t>(kNhDraftMaxRows), kCtx);
    const size_t dyn_elems = checked_add_size(ring, size_t{8}, kCtx);
    const size_t dyn_bytes = checked_mul_size(dyn_elems, sizeof(float), kCtx);
    return checked_add_size(dyn_bytes, kNhDraftAttnStaticSmemBytes, kCtx);
}

inline void validate_nh_drafter_dims(const NhDrafterHparams& h) {
    constexpr uint64_t kMaxInt = static_cast<uint64_t>(std::numeric_limits<int>::max());
    if (h.d == 0 || h.d > kMaxInt || h.d != h.target_d) {
        throw std::runtime_error("CUDA drafter: invalid or mismatched embedding_length");
    }
    if (h.group == 0 || (h.d % h.group) != 0 || (h.d / h.group) > kMaxInt / 4) {
        throw std::runtime_error("CUDA drafter: invalid conv_group_size");
    }
    if (h.ff == 0 || h.ff > kMaxInt) {
        throw std::runtime_error("CUDA drafter: invalid feed_forward_length");
    }
    if (h.n_layer < 1 || h.n_layer > kNhDraftMaxLayers) {
        throw std::runtime_error("CUDA drafter: block_count out of range [1, 256]");
    }
    if (h.n_taps == 0) {
        throw std::runtime_error("CUDA drafter: target_layers must not be empty");
    }
}

inline void validate_nh_drafter_attn(const NhDrafterHparams& h) {
    constexpr uint64_t kMaxInt = static_cast<uint64_t>(std::numeric_limits<int>::max());
    if (h.nh == 0 || h.nkv == 0 || (h.nh % h.nkv) != 0 || h.nh > kMaxInt / kNhDraftHeadDim) {
        throw std::runtime_error("CUDA drafter: invalid attention head counts");
    }
    if (h.swa == 0 || nh_drafter_attn_smem_bytes(h.swa) > kCudaDefaultMaxSmemBytes) {
        throw std::runtime_error("CUDA drafter: sliding_window out of 48 KiB shared memory bounds");
    }
}

inline void validate_nh_drafter_hparams(const NhDrafterHparams& h) {
    if (h.has_markov_context) {
        throw std::runtime_error("CUDA drafter: DSpark markov_context drafters are not supported");
    }
    if (!h.has_lilicorr || h.block_size != kNhDraftMaxRows || h.hd != kNhDraftHeadDim || h.conv_kernel != 2) {
        throw std::runtime_error("CUDA drafter: only the LiLiCorr drafter of Bolt (block 8, head 128) is supported");
    }
    validate_nh_drafter_dims(h);
    validate_nh_drafter_attn(h);
    (void)nh_drafter_max_q8_k(h.n_taps, static_cast<size_t>(h.d), static_cast<size_t>(h.ff), static_cast<size_t>(h.nh));
}

inline void check_lilicorr_model_dims(const ref::LiLiCorrParams& p) {
    if (p.n_embd <= 0 || p.hidden <= 0 || p.factor_dim <= 0 || p.mlp_hidden <= 0 || p.layers < 0)
        throw std::runtime_error("CUDA LiLiCorr: non-positive model dimension");
    if (p.heads <= 0 || (p.hidden % p.heads) != 0) throw std::runtime_error("CUDA LiLiCorr: unsupported dimensions");
}

inline void check_lilicorr_dims(const ref::LiLiCorrParams& p, int64_t vocab) {
    check_lilicorr_model_dims(p);
    if (p.block_size < 2 || p.top_k <= 0 || p.top_k > kLilicorrMaxTopK || p.slots() > kLilicorrMaxNodes ||
        p.nodes() > kLilicorrMaxNodes)
        throw std::runtime_error("CUDA LiLiCorr: unsupported dimensions");
    if (vocab <= 0 || vocab < p.top_k || vocab > std::numeric_limits<int32_t>::max())
        throw std::runtime_error("CUDA LiLiCorr: vocabulary smaller than candidate_topk or out of range");
}

inline void validate_nh_drafter_mat(const TensorInfo& t, uint64_t want_k, uint64_t want_out_rows) {
    if (t.dims.size() != 2 || t.dims[0] != want_k || t.dims[1] != want_out_rows) {
        throw std::runtime_error("CUDA drafter: tensor " + t.name + " must be 2D [" + std::to_string(want_k) + ", " +
                                 std::to_string(want_out_rows) + "]");
    }
}

inline void validate_nh_drafter_shape(const TensorInfo& t, std::initializer_list<uint64_t> want_dims) {
    if (t.dims.size() != want_dims.size() || !std::equal(want_dims.begin(), want_dims.end(), t.dims.begin())) {
        throw std::runtime_error("CUDA drafter: unexpected shape for tensor " + t.name);
    }
}

// Validate Nemotron-H dflash.target_layers: non-empty, exact count when expected_taps > 0, each tap in [0, n_layer),
// and no duplicates.
inline void nh_check_target_layers(const std::vector<int64_t>& taps, uint32_t n_layer, size_t expected_taps = 0) {
    if (n_layer == 0) {
        throw std::runtime_error("CUDA drafter: target model has no layers");
    }
    if (taps.empty() || (expected_taps > 0 && taps.size() != expected_taps)) {
        throw std::runtime_error("CUDA drafter: invalid dflash.target_layers count");
    }
    const int64_t limit = static_cast<int64_t>(n_layer);
    for (size_t i = 0; i < taps.size(); ++i) {
        if (taps[i] < 0 || taps[i] >= limit) {
            throw std::runtime_error("CUDA drafter: dflash.target_layers entry out of [0, n_layer)");
        }
        for (size_t j = 0; j < i; ++j) {
            if (taps[j] == taps[i]) {
                throw std::runtime_error("CUDA drafter: duplicate entry in dflash.target_layers");
            }
        }
    }
}

}  // namespace tona::cuda
