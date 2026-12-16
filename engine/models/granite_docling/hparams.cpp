// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/granite_docling/hparams.h"

#include <limits>
#include <stdexcept>
#include <string>

#include "models/binder.h"

namespace tona {

namespace {

uint32_t opt_u32(const Binder& b, const std::string& key, uint32_t fallback) {
    return b.gguf().has(key) ? b.u32(key) : fallback;
}

float opt_f32(const Gguf& g, const std::string& key, float fallback) {
    return g.has(key) ? static_cast<float>(g.get_float(key)) : fallback;
}

float opt_f32_pair(const Gguf& g, const std::string& primary, const std::string& alt, float fallback) {
    if (g.has(primary)) return static_cast<float>(g.get_float(primary));
    if (g.has(alt)) return static_cast<float>(g.get_float(alt));
    return fallback;
}

bool opt_bool(const Gguf& g, const std::string& key, bool fallback) {
    if (!g.has(key)) return fallback;
    const auto& v = g.kv().at(key).v;
    if (const auto* b = std::get_if<bool>(&v)) return *b;
    if (const auto* u = std::get_if<uint64_t>(&v)) return *u != 0;
    throw std::runtime_error("GraniteDocling: key " + key + " is not a boolean or uint");
}

void validate_deepstack_indexes(const GraniteDoclingVisionHparams& v) {
    for (size_t i = 0; i < v.deepstack_indexes.size(); ++i) {
        const uint32_t idx = v.deepstack_indexes[i];
        if (idx >= v.n_layer) throw std::runtime_error("GraniteDocling: deepstack_visual_indexes entry out of range");
        if (i > 0 && idx <= v.deepstack_indexes[i - 1])
            throw std::runtime_error("GraniteDocling: deepstack_visual_indexes must be strictly ascending");
    }
}

void validate_vision_grid(const GraniteDoclingVisionHparams& v, uint32_t text_d) {
    if (v.num_channels == 0 || v.out_d != text_d || v.out_d % 4 != 0)
        throw std::runtime_error("GraniteDocling: invalid vision channel or output projection size");
    const uint32_t side = v.grid_side();
    if (side == 0 || side > GraniteDoclingVisionHparams::kMaxGridSide)
        throw std::runtime_error("GraniteDocling: vision grid side out of range");
    if (static_cast<uint64_t>(side) * side > std::numeric_limits<uint32_t>::max())
        throw std::runtime_error("GraniteDocling: vision patch count exceeds uint32_t");
    if (v.scale_factor == 0 || side % v.scale_factor != 0)
        throw std::runtime_error("GraniteDocling: vision grid side not divisible by scale_factor");
    if (v.use_fine_route && (v.scale_factor < 2 || v.scale_factor % 2 != 0))
        throw std::runtime_error("GraniteDocling: fine route requires even scale_factor >= 2");
    validate_deepstack_indexes(v);
}

void validate_vision(const GraniteDoclingVisionHparams& v, uint32_t text_d) {
    if (v.n_layer == 0 || v.d == 0 || v.d_ff == 0 || v.n_head == 0)
        throw std::runtime_error("GraniteDocling: zero dimension in vision hyperparameters");
    if (v.d % v.n_head != 0 || v.patch_size == 0 || v.image_size == 0 ||
        v.image_size > GraniteDoclingVisionHparams::kMaxImageSize || v.image_size % v.patch_size != 0)
        throw std::runtime_error("GraniteDocling: invalid vision head or patch geometry");
    validate_vision_grid(v, text_d);
}

void validate_text_hparams(const GraniteDoclingHparams& h) {
    if (h.n_layer == 0 || h.d == 0 || h.d_ff == 0 || h.n_head == 0 || h.n_head_kv == 0 || h.head_dim == 0)
        throw std::runtime_error("GraniteDoclingModel: zero dimension in hyperparameters");
    if (h.n_head % h.n_head_kv != 0 || h.n_rot == 0 || h.n_rot > h.head_dim || h.n_rot % 2 != 0)
        throw std::runtime_error("GraniteDoclingModel: invalid head or RoPE geometry");
    if (h.logits_scaling <= 0.0f || h.attention_multiplier <= 0.0f || h.embedding_multiplier <= 0.0f)
        throw std::runtime_error("GraniteDoclingModel: non-positive muP multiplier");
}

GraniteDoclingVisionHparams read_vision_hparams(const Binder& b, uint32_t text_d) {
    const Gguf& g = b.gguf();
    GraniteDoclingVisionHparams v{};
    v.n_layer = b.u32("granite_docling.vision.block_count");
    v.d = b.u32("granite_docling.vision.embedding_length");
    v.d_ff = b.u32("granite_docling.vision.feed_forward_length");
    v.n_head = b.u32("granite_docling.vision.attention.head_count");
    v.image_size = opt_u32(b, "granite_docling.vision.image_size", 512);
    v.patch_size = opt_u32(b, "granite_docling.vision.patch_size", 16);
    v.num_channels = opt_u32(b, "granite_docling.vision.num_channels", 3);
    v.out_d = opt_u32(b, "granite_docling.vision.out_hidden_size", text_d);
    v.scale_factor = opt_u32(b, "granite_docling.vision.scale_factor", 4);
    v.use_fine_route = opt_bool(g, "granite_docling.vision.use_fine_route", false);
    v.layer_norm_eps = opt_f32(g, "granite_docling.vision.layer_norm_epsilon", 1e-6f);
    v.density_router_d = opt_u32(b, "granite_docling.vision.density_router_hidden_size", 0);
    v.density_router_thr = opt_f32(g, "granite_docling.vision.density_router_threshold", 0.4f);
    if (g.has("granite_docling.vision.deepstack_visual_indexes")) {
        for (int64_t idx : g.get_int_array("granite_docling.vision.deepstack_visual_indexes")) {
            if (idx < 0 || idx > std::numeric_limits<uint32_t>::max())
                throw std::runtime_error("GraniteDocling: deepstack index out of range");
            v.deepstack_indexes.push_back(static_cast<uint32_t>(idx));
        }
    }
    validate_vision(v, text_d);
    return v;
}

}  // namespace

GraniteDoclingHparams read_granite_docling_hparams(const Gguf& g) {
    const std::string arch = g.get_string("general.architecture");
    if (arch != "granite_docling") throw std::runtime_error("GraniteDoclingModel: unexpected architecture " + arch);
    const Binder b(g, "GraniteDocling");
    GraniteDoclingHparams h{};
    h.n_layer = b.u32("granite_docling.block_count");
    h.d = b.u32("granite_docling.embedding_length");
    h.d_ff = b.u32("granite_docling.feed_forward_length");
    h.n_head = b.u32("granite_docling.attention.head_count");
    h.n_head_kv = b.u32("granite_docling.attention.head_count_kv");
    h.head_dim = opt_u32(b, "granite_docling.attention.key_length", h.n_head ? h.d / h.n_head : 0);
    h.n_rot = opt_u32(b, "granite_docling.rope.dimension_count", h.head_dim);
    h.native_context = opt_u32(b, "granite_docling.context_length", 32768);
    h.rms_eps = opt_f32(g, "granite_docling.attention.layer_norm_rms_epsilon", 1e-5f);
    h.rope_base = opt_f32(g, "granite_docling.rope.freq_base", 1e7f);
    h.embedding_multiplier =
        opt_f32_pair(g, "granite_docling.embedding_scale", "granite_docling.embedding_multiplier", 1.0f);
    h.residual_multiplier =
        opt_f32_pair(g, "granite_docling.residual_scale", "granite_docling.residual_multiplier", 1.0f);
    const float default_attn = h.head_dim > 0 ? 1.0f / static_cast<float>(h.head_dim) : 0.0f;
    h.attention_multiplier =
        opt_f32_pair(g, "granite_docling.attention.scale", "granite_docling.attention_multiplier", default_attn);
    h.logits_scaling = opt_f32_pair(g, "granite_docling.logit_scale", "granite_docling.logits_scaling", 1.0f);
    const uint32_t img_tok = opt_u32(b, "granite_docling.image_token_id", 100337);
    b.check(img_tok <= static_cast<uint32_t>(std::numeric_limits<int32_t>::max()), "image_token_id out of range");
    h.image_token_id = static_cast<int32_t>(img_tok);
    h.num_mtp_layers = opt_u32(b, "granite_docling.mtp_layer_count", 0);
    validate_text_hparams(h);
    if (g.has("granite_docling.vision.block_count")) {
        h.has_vision = true;
        h.vision = read_vision_hparams(b, h.d);
    }
    return h;
}

GraniteDoclingHparams granite_docling_500m_preset() {
    GraniteDoclingHparams h{};
    h.n_layer = 28;
    h.d = 1024;
    h.d_ff = 2048;
    h.n_head = 16;
    h.n_head_kv = 4;
    h.head_dim = 64;
    h.n_rot = 64;
    h.vocab = 133800;
    h.native_context = 32768;
    h.rms_eps = 1e-5f;
    h.rope_base = 1e7f;
    h.embedding_multiplier = 12.0f;
    h.residual_multiplier = 0.263f;
    h.attention_multiplier = 0.015625f;  // 1 / 64
    h.logits_scaling = 4.0f;
    h.image_token_id = 100337;
    h.num_mtp_layers = 3;
    h.has_vision = true;
    h.vision = {12, 768, 3072, 12, 512, 16, 3, 1024, 4, true, 1e-6f, 128, 0.4f, {3, 7, 10}};
    return h;
}

GraniteDoclingHparams granite_docling_2b_preset() {
    GraniteDoclingHparams h{};
    h.n_layer = 24;
    h.d = 2048;
    h.d_ff = 8192;
    h.n_head = 16;
    h.n_head_kv = 4;
    h.head_dim = 128;
    h.n_rot = 128;
    h.vocab = 133800;
    h.native_context = 131072;
    h.rms_eps = 1e-5f;
    h.rope_base = 1e7f;
    h.embedding_multiplier = 12.0f;
    h.residual_multiplier = 0.22f;
    h.attention_multiplier = 0.0078125f;  // 1 / 128
    h.logits_scaling = 8.0f;
    h.image_token_id = 100337;
    h.num_mtp_layers = 3;
    h.has_vision = true;
    h.vision = {27, 1152, 4304, 16, 512, 16, 3, 2048, 2, false, 1e-6f, 0, 0.4f, {8, 16, 24}};
    return h;
}

}  // namespace tona
