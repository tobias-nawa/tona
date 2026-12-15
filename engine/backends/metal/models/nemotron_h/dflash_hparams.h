// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure C++ GGUF hyperparameter parsing and validation for Metal DFlash and LiLiCorr passes.
// Shared by dflash.mm, lilicorr.mm, and host unit tests (no Metal SDK required).
#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "backends/metal/kernels/params.h"
#include "gguf/gguf.h"
#include "models/nemotron_h/ref/lilicorr.h"

namespace tona::metal::nh {

constexpr int DF_BMAX = 8;

struct DFlashHparams {
    int64_t d = 0, n_head = 0, n_kv = 0, hd = 0, ff = 0, n_swa = 0, group = 0, rank = 0;
    int block_size = 8;
    float eps = 1e-6f, rope_base = 10000.0f;
    bool has_lilicorr = false;
    std::vector<int64_t> target_layers;
};

inline int64_t read_pos_i64(const Gguf& g, const char* key, const char* msg) {
    const uint64_t v = g.get_uint(key);
    if (v == 0 || v > (uint64_t)std::numeric_limits<int64_t>::max()) throw std::runtime_error(msg);
    return (int64_t)v;
}

inline int64_t read_nonneg_i64(const Gguf& g, const char* key, const char* msg) {
    const uint64_t v = g.get_uint(key);
    if (v > (uint64_t)std::numeric_limits<int64_t>::max()) throw std::runtime_error(msg);
    return (int64_t)v;
}

inline void check_dflash_target_layers(const std::vector<int64_t>& taps, uint32_t n_layer) {
    if (taps.empty()) throw std::runtime_error("Metal DFlash: target_layers must not be empty");
    for (size_t i = 0; i < taps.size(); ++i) {
        const int64_t l = taps[i];
        if (l < 0 || l >= static_cast<int64_t>(n_layer))
            throw std::runtime_error("Metal: DFlash target_layer out of range");
        for (size_t j = 0; j < i; ++j) {
            if (taps[j] == l) throw std::runtime_error("Metal: DFlash duplicate target_layer");
        }
    }
}

inline void validate_metal_dflash_shapes(const DFlashHparams& h, int64_t target_d) {
    const char* bad = "Metal DFlash: unsupported drafter shapes";
    if (h.d != target_d || h.n_head <= 0 || h.n_kv <= 0 || h.hd <= 0 || h.ff <= 0 || h.target_layers.empty())
        throw std::runtime_error(bad);
    if ((h.hd != 128 && h.hd > 32) || (h.hd % 2) != 0 || h.n_head % h.n_kv != 0 || h.n_head / h.n_kv > 32)
        throw std::runtime_error(bad);
}

inline DFlashHparams read_metal_dflash_hparams(const Gguf& g, int64_t target_d) {
    if (g.get_string("general.architecture") != "dflash") throw std::runtime_error("Metal DFlash: not a dflash file");
    const char* bad_shape = "Metal DFlash: unsupported drafter shapes";
    const char* bad_cfg = "Metal DFlash: unsupported kernel/group/block_size";
    DFlashHparams h;
    h.d = read_pos_i64(g, "dflash.embedding_length", bad_shape);
    h.n_head = read_pos_i64(g, "dflash.attention.head_count", bad_shape);
    h.n_kv = read_pos_i64(g, "dflash.attention.head_count_kv", bad_shape);
    h.hd = read_pos_i64(g, "dflash.attention.key_length", bad_shape);
    h.ff = read_pos_i64(g, "dflash.feed_forward_length", bad_shape);
    h.n_swa =
        g.has("dflash.attention.sliding_window") ? read_nonneg_i64(g, "dflash.attention.sliding_window", bad_shape) : 0;
    const uint64_t raw_bs = g.has("dflash.block_size") ? g.get_uint("dflash.block_size") : 16u;
    if (raw_bs < 2u || raw_bs > (uint64_t)DF_BMAX) throw std::runtime_error(bad_cfg);
    h.block_size = (int)raw_bs;
    h.group = read_pos_i64(g, "dflash.conv_group_size", bad_cfg);
    h.rank = g.has("dflash.selector_rank") ? read_nonneg_i64(g, "dflash.selector_rank", bad_shape) : 0;
    h.eps = (float)g.get_float("dflash.attention.layer_norm_rms_epsilon");
    h.rope_base = (float)g.get_float("dflash.rope.freq_base");
    h.target_layers = g.get_int_array("dflash.target_layers");
    h.has_lilicorr = g.has("lilicorr.candidate_topk") && g.get_uint("lilicorr.candidate_topk") > 0;
    if (g.get_uint("dflash.conv_kernel_size") != 2 || h.d % h.group != 0) throw std::runtime_error(bad_cfg);
    validate_metal_dflash_shapes(h, target_d);
    return h;
}

inline ref::LiLiCorrParams read_metal_lilicorr_params(const Gguf& g, int64_t d, int64_t n_layer_base, int block_size,
                                                      float eps) {
    const char* bad = "Metal LiLiCorr: unsupported dimensions";
    if (d <= 0 || n_layer_base < 0 || block_size < 2 || block_size > DF_BMAX) throw std::runtime_error(bad);
    const uint64_t raw_topk = g.get_uint("lilicorr.candidate_topk");
    if (raw_topk == 0 || raw_topk > LC_TOPK_MAX) throw std::runtime_error(bad);
    ref::LiLiCorrParams p;
    p.n_embd = d;
    p.n_layer_base = n_layer_base;
    p.block_size = block_size;
    p.hidden = read_pos_i64(g, "lilicorr.hidden_size", bad);
    p.top_k = (int64_t)raw_topk;
    p.heads = read_pos_i64(g, "lilicorr.num_heads", bad);
    p.layers = read_pos_i64(g, "lilicorr.num_layers", bad);
    p.factor_dim = read_pos_i64(g, "lilicorr.factor_dim", bad);
    p.mlp_hidden = read_pos_i64(g, "lilicorr.mlp_hidden_size", bad);
    p.rms_eps = eps;
    p.vector_eps = g.has("lilicorr.vector_eps") ? (float)g.get_float("lilicorr.vector_eps") : 1.0e-4f;
    p.logit_scale = g.has("lilicorr.logit_scale") ? (float)g.get_float("lilicorr.logit_scale") : 8.0f;
    if (p.hidden % p.heads != 0 || p.layers > std::numeric_limits<int64_t>::max() - p.n_layer_base)
        throw std::runtime_error(bad);
    const int64_t hd = p.hidden / p.heads;
    if (hd != 128 && hd > 32) throw std::runtime_error(bad);
    return p;
}

inline void validate_metal_lilicorr_dims(const ref::LiLiCorrParams& p, int64_t vocab) {
    if (p.top_k <= 0 || p.top_k > LC_TOPK_MAX) throw std::runtime_error("Metal LiLiCorr: unsupported dimensions");
    if (vocab <= 0 || vocab < p.top_k)
        throw std::runtime_error("Metal LiLiCorr: vocabulary smaller than candidate_topk");
    if (vocab > std::numeric_limits<int32_t>::max())
        throw std::runtime_error("Metal LiLiCorr: vocabulary exceeds int32 token index limit");
}

}  // namespace tona::metal::nh
