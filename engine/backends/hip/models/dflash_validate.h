// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host hyperparameter and weight-tensor validation for HIP megakernel DFlash drafters (Nemotron-H and Qwen4Exp).
// Shared by model draft builders and CPU unit tests without requiring HIP headers.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include "core/backend_types.h"
#include "gguf/gguf.h"
#include "gguf/quant.h"
#include "models/binder.h"

namespace tona::gpu {

inline constexpr int kDflashMaxLayers = 256;   // matches ref::DFlash kMaxDraftLayers (models/nemotron_h/dflash.cpp)
inline constexpr int kDflashHeadDim = 128;     // op_dqk / op_dattn fixed 128-dim head kernels
inline constexpr int kDflashConvKernel = 2;    // op_dconv fixed 2-tap dynamic convolution
inline constexpr int kDflashMaxCells = 4096;   // matches MEGA_MAX_CELLS (runtime/mega_types.h)
inline constexpr int kDflashLdsScratch = 512;  // op_dattn LDS partial buffer tail (kernels/ops/mega_op_dattn.h)
inline constexpr int kDflashMaxSwaCells = kDflashMaxCells - kDflashLdsScratch;
inline constexpr uint32_t kDflashTypeF32 = 0;    // GGML_TYPE_F32
inline constexpr uint32_t kDflashTypeBf16 = 30;  // GGML_TYPE_BF16

struct DflashTargetSpec {
    int target_d = 0;
    int target_n_layer = 0;
    int64_t max_ctx = 0;
    bool allow_lilicorr = false;
    bool allow_extra_quants = false;
    bool allow_scales = false;
    bool allow_sinks = false;
};

struct ValidatedDflashDims {
    int nh = 0;
    int nkv = 0;
    int hd = 0;
    int ff = 0;
    int layers = 0;
    int group = 0;
    int swa = 0;
    int block_size = 8;
    int rank = 0;
    int qd = 0;
    int kvd = 0;
    int p4 = 0;
    int ring = 0;
    int nfeat = 0;
    float eps = 0.0f;
    float base = 0.0f;
    bool has_lilicorr = false;
    std::vector<int64_t> target_layers;
};

// Safe host guard for OP_DBF16_MV (16-row WMMA tiles, 32-element K steps, 2D BF16 matrix).
inline bool dflash_bf16_wmma_ok(const TensorInfo& t) {
    if (t.type != kDflashTypeBf16 || t.dims.size() != 2) return false;
    const uint64_t in = t.dims[0];
    const uint64_t rows = t.dims[1];
    const auto lim = static_cast<uint64_t>(std::numeric_limits<int>::max());
    if (in == 0 || rows == 0 || in > lim || rows > lim) return false;
    return (in % 32u) == 0u && (rows % 16u) == 0u;
}

// Formats implemented by the megakernel matvec path (matvec_phase.h: base formats, plus IQ2_XXS/NVFP4 on Bolt).
inline bool dflash_matvec_type_ok(uint32_t type, bool allow_extra_quants) {
    static constexpr uint32_t kBase[] = {0, 1, 8, 12, 13, 14, 18, 20, 21, 22, 23, 30, 42};
    if (std::find(std::begin(kBase), std::end(kBase), type) != std::end(kBase)) return true;
    return allow_extra_quants && (type == 16u || type == 40u);
}

inline void check_dflash_mat_tensor(const TensorInfo& t, uint64_t expected_in, uint64_t expected_rows,
                                    bool allow_extra_quants) {
    if (!t.data) throw std::runtime_error("gpu::Mega: drafter tensor has null data: " + t.name);
    if (t.dims.size() != 2 || expected_in == 0 || expected_rows == 0 || t.dims[0] != expected_in ||
        t.dims[1] != expected_rows)
        throw std::runtime_error("gpu::Mega: drafter tensor shape mismatch: " + t.name);
    if (!dflash_matvec_type_ok(t.type, allow_extra_quants))
        throw std::runtime_error(std::format("gpu::Mega: unsupported drafter quant type {} for {}", t.type, t.name));
    const GgmlTypeInfo* ti = ggml_type_info(t.type);
    if (!ti || (expected_in % 32u) != 0u || (expected_in % ti->block_elems) != 0u)
        throw std::runtime_error("gpu::Mega: drafter tensor row alignment invalid: " + t.name);
    const uint64_t need_bytes = (t.elements() / ti->block_elems) * ti->block_bytes;
    if (t.bytes < need_bytes) throw std::runtime_error("gpu::Mega: drafter tensor byte size truncated: " + t.name);
}

inline void check_dflash_f32_tensor(const TensorInfo& t, const std::vector<uint64_t>& expected_dims) {
    if (!t.data) throw std::runtime_error("gpu::Mega: drafter tensor has null data: " + t.name);
    if (t.dims != expected_dims) throw std::runtime_error("gpu::Mega: drafter tensor shape mismatch: " + t.name);
    if (!dequant_supported(t.type) || !row_contiguous(t.type))
        throw std::runtime_error(std::format("gpu::Mega: unsupported drafter quant type {} for {}", t.type, t.name));
    const GgmlTypeInfo* ti = ggml_type_info(t.type);
    const uint64_t elems = t.elements();
    if (!ti || elems == 0 || (elems % ti->block_elems) != 0u)
        throw std::runtime_error("gpu::Mega: drafter tensor alignment invalid: " + t.name);
    const uint64_t need_bytes = (elems / ti->block_elems) * ti->block_bytes;
    if (t.bytes < need_bytes) throw std::runtime_error("gpu::Mega: drafter tensor byte size truncated: " + t.name);
}

inline void check_dflash_opt_scale(Binder& b, const std::string& name) {
    const TensorInfo* t = b.optional(name, {1});
    if (!t) return;
    if (t->type != kDflashTypeF32 || !t->data || t->bytes < sizeof(float))
        throw std::runtime_error("gpu::Mega: " + t->name + " is not a single F32 value");
}

inline void check_dflash_bool_false(const Gguf& g, const char* key, const char* err_msg) {
    const auto it = g.kv().find(key);
    if (it == g.kv().end()) return;
    const bool* flag = std::get_if<bool>(&it->second.v);
    if (!flag || *flag) throw std::runtime_error(err_msg);
}

inline void check_dflash_flags(const Gguf& g) {
    if (g.get_string("general.architecture") != "dflash")
        throw std::runtime_error("gpu::Mega: drafter is not a dflash file");
    check_dflash_bool_false(g, "dflash.has_markov_context",
                            "gpu::Mega: DSpark Markov drafter is not supported in DFlash program");
    check_dflash_bool_false(g, "dflash.attention.causal", "gpu::Mega: causal drafter is not supported");
}

inline int read_dflash_int(const Gguf& g, const char* key, int min_val, int max_val) {
    const uint64_t v = g.get_uint(key);
    if (v < static_cast<uint64_t>(min_val) || v > static_cast<uint64_t>(max_val))
        throw std::runtime_error(std::format("gpu::Mega: drafter {} out of range: {}", key, v));
    return static_cast<int>(v);
}

inline std::vector<int64_t> validate_dflash_taps(const Gguf& g, const DflashTargetSpec& spec,
                                                 const std::vector<int64_t>& feat_layers, int& out_nfeat) {
    const std::vector<int64_t> taps = g.get_int_array("dflash.target_layers");
    if (taps.empty()) throw std::runtime_error("gpu::Mega: drafter target_layers is empty");
    if (spec.target_n_layer <= 0) throw std::runtime_error("gpu::Mega: invalid target layer count");
    for (int64_t layer : taps) {
        if (layer < 0 || layer >= static_cast<int64_t>(spec.target_n_layer))
            throw std::runtime_error("gpu::Mega: drafter target_layers entry out of range");
    }
    std::vector<int64_t> sorted = taps;
    std::sort(sorted.begin(), sorted.end());
    if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
        throw std::runtime_error("gpu::Mega: duplicate entry in drafter target_layers");
    if (feat_layers != taps) throw std::runtime_error("gpu::Mega: feat_layers do not match the drafter");
    const uint64_t max_taps =
        static_cast<uint64_t>(std::numeric_limits<int>::max()) / static_cast<uint64_t>(spec.target_d);
    if (taps.size() > max_taps) throw std::runtime_error("gpu::Mega: drafter feature dimension overflow");
    out_nfeat = static_cast<int>(taps.size()) * spec.target_d;
    return taps;
}

inline void validate_dflash_head_mode(const Gguf& g, const DflashTargetSpec& spec, ValidatedDflashDims& D) {
    D.has_lilicorr = g.has("lilicorr.candidate_topk") && g.get_uint("lilicorr.candidate_topk") > 0;
    if (D.has_lilicorr && !spec.allow_lilicorr)
        throw std::runtime_error("gpu::Mega: LiLiCorr drafter is not supported for this model");
    if (D.has_lilicorr && g.has("dflash.selector_top_k") && g.get_uint("dflash.selector_top_k") > 0)
        throw std::runtime_error("gpu::Mega: drafter declares both DFlash2 selector and LiLiCorr");
    const int max_bs = D.has_lilicorr ? backend::BMAX : std::numeric_limits<int>::max();
    D.block_size = g.has("dflash.block_size") ? read_dflash_int(g, "dflash.block_size", 2, max_bs) : 8;
    D.rank = D.has_lilicorr ? 0 : read_dflash_int(g, "dflash.selector_rank", 1, std::numeric_limits<int>::max());
}

inline void validate_dflash_window(const Gguf& g, const DflashTargetSpec& spec, ValidatedDflashDims& D) {
    if (spec.max_ctx <= 0) throw std::runtime_error("gpu::Mega: invalid max_ctx for drafter");
    if (g.has("dflash.attention.sliding_window")) {
        D.swa = read_dflash_int(g, "dflash.attention.sliding_window", 0, kDflashMaxSwaCells - backend::BMAX);
    } else {
        D.swa = 0;
    }
    if (D.swa == 0 && spec.max_ctx > kDflashMaxSwaCells)
        throw std::runtime_error("gpu::Mega: drafter context exceeds fixed kernel LDS limit");
    const int64_t ring =
        D.swa > 0 ? std::min<int64_t>(static_cast<int64_t>(D.swa) + 2 * backend::BMAX, spec.max_ctx) : spec.max_ctx;
    if (ring <= 0 || ring > std::numeric_limits<int>::max())
        throw std::runtime_error("gpu::Mega: invalid drafter KV ring size");
    D.ring = static_cast<int>(ring);
}

inline ValidatedDflashDims validate_dflash_hparams(const Gguf& g, const DflashTargetSpec& spec,
                                                   const std::vector<int64_t>& feat_layers) {
    check_dflash_flags(g);
    if (spec.target_d <= 0 || (spec.target_d % 32) != 0)
        throw std::runtime_error("gpu::Mega: invalid target embedding dimension for drafter");
    if (g.get_uint("dflash.embedding_length") != static_cast<uint64_t>(spec.target_d) ||
        g.get_uint("dflash.conv_kernel_size") != static_cast<uint64_t>(kDflashConvKernel) ||
        g.get_uint("dflash.attention.key_length") != static_cast<uint64_t>(kDflashHeadDim))
        throw std::runtime_error("gpu::Mega: the drafter does not match the fixed kernel assumptions");
    ValidatedDflashDims D{};
    D.hd = kDflashHeadDim;
    D.nh = read_dflash_int(g, "dflash.attention.head_count", 1, std::numeric_limits<int>::max() / kDflashHeadDim);
    D.nkv = read_dflash_int(g, "dflash.attention.head_count_kv", 1, D.nh);
    if (D.nh % D.nkv != 0) throw std::runtime_error("gpu::Mega: drafter head_count not divisible by head_count_kv");
    D.ff = read_dflash_int(g, "dflash.feed_forward_length", 1, std::numeric_limits<int>::max());
    if (D.ff % 32 != 0) throw std::runtime_error("gpu::Mega: drafter feed_forward_length must be a multiple of 32");
    D.layers = read_dflash_int(g, "dflash.block_count", 1, kDflashMaxLayers);
    D.group = read_dflash_int(g, "dflash.conv_group_size", 1, spec.target_d);
    if (spec.target_d % D.group != 0 || spec.target_d / D.group > std::numeric_limits<int>::max() / 4)
        throw std::runtime_error("gpu::Mega: drafter embedding_length not divisible by conv_group_size");
    D.eps = static_cast<float>(g.get_float("dflash.attention.layer_norm_rms_epsilon"));
    D.base = static_cast<float>(g.get_float("dflash.rope.freq_base"));
    if (!std::isfinite(D.eps) || D.eps < 0.0f || !std::isfinite(D.base) || D.base <= 0.0f)
        throw std::runtime_error("gpu::Mega: invalid drafter norm epsilon or RoPE base");
    validate_dflash_head_mode(g, spec, D);
    validate_dflash_window(g, spec, D);
    D.target_layers = validate_dflash_taps(g, spec, feat_layers, D.nfeat);
    D.qd = D.nh * D.hd;
    D.kvd = D.nkv * D.hd;
    D.p4 = 4 * (spec.target_d / D.group);
    return D;
}

inline void validate_dflash_layer_tensors(Binder& b, const ValidatedDflashDims& D, const DflashTargetSpec& spec,
                                          int l) {
    const auto d = static_cast<uint64_t>(spec.target_d);
    const auto qd = static_cast<uint64_t>(D.qd);
    const auto kvd = static_cast<uint64_t>(D.kvd);
    const auto p4 = static_cast<uint64_t>(D.p4);
    const auto ff = static_cast<uint64_t>(D.ff);
    const auto hd = static_cast<uint64_t>(D.hd);
    const std::string p = std::format("blk.{}.", l);
    auto mat = [&](const char* name, uint64_t in, uint64_t rows) {
        check_dflash_mat_tensor(*b.need(p + name, {in, rows}), in, rows, spec.allow_extra_quants);
    };
    auto f32 = [&](const char* name, const std::vector<uint64_t>& dims) {
        check_dflash_f32_tensor(*b.need(p + name, dims), dims);
    };
    f32("attn_norm.weight", {d});
    f32("attn_conv_base", {d, kDflashConvKernel, 2});
    mat("attn_conv_proj.weight", d, p4);
    mat("attn_q.weight", d, qd);
    mat("attn_k.weight", d, kvd);
    mat("attn_v.weight", d, kvd);
    f32("attn_q_norm.weight", {hd});
    f32("attn_k_norm.weight", {hd});
    if (spec.allow_sinks) {
        if (const TensorInfo* sk = b.optional(p + "attn_sinks.weight", {static_cast<uint64_t>(D.nh)}))
            check_dflash_f32_tensor(*sk, {static_cast<uint64_t>(D.nh)});
    }
    mat("attn_output.weight", qd, d);
    f32("ffn_norm.weight", {d});
    f32("ffn_conv_base", {d, kDflashConvKernel, 2});
    mat("ffn_conv_proj.weight", d, p4);
    mat("ffn_gate.weight", d, ff);
    mat("ffn_up.weight", d, ff);
    mat("ffn_down.weight", ff, d);
    if (spec.allow_scales) {
        for (const char* s : {"attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"})
            check_dflash_opt_scale(b, std::format("{}{}.scale", p, s));
    }
}

inline void validate_dflash_tensors(const Gguf& g, const ValidatedDflashDims& D, const DflashTargetSpec& spec) {
    Binder b(g, "gpu::Mega");
    const auto d = static_cast<uint64_t>(spec.target_d);
    const auto nfeat = static_cast<uint64_t>(D.nfeat);
    check_dflash_mat_tensor(*b.need("fc.weight", {nfeat, d}), nfeat, d, spec.allow_extra_quants);
    if (spec.allow_scales) check_dflash_opt_scale(b, "fc.scale");
    check_dflash_f32_tensor(*b.need("enc.output_norm.weight", {d}), {d});
    check_dflash_f32_tensor(*b.need("output_norm.weight", {d}), {d});
    if (!D.has_lilicorr) {
        const auto rank = static_cast<uint64_t>(D.rank);
        check_dflash_mat_tensor(*b.need("selector_hidden.weight", {d, rank}), d, rank, spec.allow_extra_quants);
    }
    for (int l = 0; l < D.layers; l++) validate_dflash_layer_tensors(b, D, spec, l);
}

inline ValidatedDflashDims validate_dflash_program(const Gguf& g, const DflashTargetSpec& spec,
                                                   const std::vector<int64_t>& feat_layers) {
    const ValidatedDflashDims D = validate_dflash_hparams(g, spec, feat_layers);
    validate_dflash_tensors(g, D, spec);
    return D;
}

}  // namespace tona::gpu
