// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Tiny synthetic vision towers (qwen3vl_merger, inkling2v, pixtral, nemotron_omni) as mmproj GGUFs with deterministic
// pseudo-random F32 weights, written by hand (independent of the loader under test).
#pragma once

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "testing/test_support.h"

namespace tona::test {

struct TinyTower {
    int n_layer = 1, E = 8, heads = 2, F = 16, P = 2, proj = 6, grid = 3;
    const char* projector = "qwen3vl_merger";
    bool drop_tensor = false;          // omit a required tensor to test loader refusal
    int n_registers = 3;               // nemotron_omni register count (1 tests 1D v.class_embd)
    int mlp_inter = 12;                // nemotron_omni projector hidden dim
    bool use_vision_proj_key = false;  // write clip.vision.projector_type instead of clip.projector_type
    bool with_opt_bias = true;         // optional mm.1.bias / mm.2.bias for inkling2v & pixtral
};

namespace vision_fix_detail {

struct Entry {
    std::string name;
    std::vector<uint64_t> dims;
};

inline void write_triple(GgufWriter& w, const char* key, float v) {
    w.str(key);
    w.put<uint32_t>(GgufWriter::ARR), w.put<uint32_t>(GgufWriter::F32), w.put<uint64_t>(3);
    for (int i = 0; i < 3; i++) w.put<float>(v);
}

inline bool has_sub(const std::string& s, const char* sub) {
#if __cplusplus >= 202302L
    return s.contains(sub);
#else
    return s.find(sub) != std::string::npos;
#endif
}

inline void write_tensors(GgufWriter& w, const std::vector<Entry>& es, const std::filesystem::path& path) {
    uint64_t off = 0;
    for (const Entry& e : es) {
        uint64_t n = 4;
        for (const uint64_t d : e.dims) n *= d;
        w.tensor(e.name, e.dims, 0, off);
        off += (n + 31) / 32 * 32;
    }
    w.align();
    uint32_t s = 12345;
    for (const Entry& e : es) {
        uint64_t n = 1;
        for (const uint64_t d : e.dims) n *= d;
        const bool norm_w = (has_sub(e.name, "ln") || has_sub(e.name, "norm") || has_sub(e.name, "mlp.0") ||
                             has_sub(e.name, "ls1") || has_sub(e.name, "ls2")) &&
                            has_sub(e.name, "weight");
        for (uint64_t i = 0; i < n; i++) {
            s = s * 1664525u + 1013904223u;
            const float r = (float(s >> 8) / float(1 << 24) - 0.5f) * 0.4f;  // [-0.2, 0.2)
            w.put<float>(norm_w ? 1.0f + r * 0.25f : r);
        }
        w.align();
    }
    w.save(path);
}

inline void add_sep_qkv_bias_layer(std::vector<Entry>& es, int i, uint64_t E, uint64_t F, bool with_ls) {
    const std::string b = "v.blk." + std::to_string(i) + ".";
    es.push_back({b + "ln1.weight", {E}}), es.push_back({b + "ln1.bias", {E}});
    es.push_back({b + "attn_q.weight", {E, E}}), es.push_back({b + "attn_q.bias", {E}});
    es.push_back({b + "attn_k.weight", {E, E}}), es.push_back({b + "attn_k.bias", {E}});
    es.push_back({b + "attn_v.weight", {E, E}}), es.push_back({b + "attn_v.bias", {E}});
    es.push_back({b + "attn_out.weight", {E, E}}), es.push_back({b + "attn_out.bias", {E}});
    if (with_ls) es.push_back({b + "ls1.weight", {E}});
    es.push_back({b + "ln2.weight", {E}}), es.push_back({b + "ln2.bias", {E}});
    es.push_back({b + "ffn_up.weight", {E, F}}), es.push_back({b + "ffn_up.bias", {F}});
    es.push_back({b + "ffn_down.weight", {F, E}}), es.push_back({b + "ffn_down.bias", {E}});
    if (with_ls) es.push_back({b + "ls2.weight", {E}});
}

}  // namespace vision_fix_detail

inline void write_tiny_mmproj(const std::filesystem::path& path, const TinyTower& t = {}) {
    using vision_fix_detail::Entry;
    std::vector<Entry> es;
    const uint64_t E = t.E, F = t.F, P = t.P, M = 4 * E;
    es.push_back({"v.patch_embd.weight", {P, P, 3, E}});
    es.push_back({"v.patch_embd.weight.1", {P, P, 3, E}});
    es.push_back({"v.patch_embd.bias", {E}});
    es.push_back({"v.position_embd.weight", {E, uint64_t(t.grid * t.grid)}});
    for (int i = 0; i < t.n_layer; i++) {
        const std::string b = "v.blk." + std::to_string(i) + ".";
        es.push_back({b + "ln1.weight", {E}}), es.push_back({b + "ln1.bias", {E}});
        es.push_back({b + "attn_qkv.weight", {E, 3 * E}}), es.push_back({b + "attn_qkv.bias", {3 * E}});
        es.push_back({b + "attn_out.weight", {E, E}}), es.push_back({b + "attn_out.bias", {E}});
        es.push_back({b + "ln2.weight", {E}}), es.push_back({b + "ln2.bias", {E}});
        es.push_back({b + "ffn_up.weight", {E, F}}), es.push_back({b + "ffn_up.bias", {F}});
        es.push_back({b + "ffn_down.weight", {F, E}}), es.push_back({b + "ffn_down.bias", {E}});
    }
    es.push_back({"v.post_ln.weight", {E}});
    if (!t.drop_tensor) es.push_back({"v.post_ln.bias", {E}});
    es.push_back({"mm.0.weight", {M, M}}), es.push_back({"mm.0.bias", {M}});
    es.push_back({"mm.2.weight", {M, uint64_t(t.proj)}}), es.push_back({"mm.2.bias", {uint64_t(t.proj)}});

    GgufWriter w;
    w.header(es.size(), 12);
    w.kv_str("general.architecture", "clip");
    w.kv_str(t.use_vision_proj_key ? "clip.vision.projector_type" : "clip.projector_type", t.projector);
    w.kv_u32("clip.vision.block_count", t.n_layer);
    w.kv_u32("clip.vision.embedding_length", t.E);
    w.kv_u32("clip.vision.attention.head_count", t.heads);
    w.kv_u32("clip.vision.feed_forward_length", t.F);
    w.kv_u32("clip.vision.patch_size", t.P);
    w.kv_u32("clip.vision.projection_dim", t.proj);
    w.kv_u32("clip.vision.spatial_merge_size", 2);
    w.kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);
    vision_fix_detail::write_triple(w, "clip.vision.image_mean", 0.5f);
    vision_fix_detail::write_triple(w, "clip.vision.image_std", 0.5f);
    vision_fix_detail::write_tensors(w, es, path);
}

inline void write_tiny_inkling2v(const std::filesystem::path& path, const TinyTower& t = {}) {
    using vision_fix_detail::Entry;
    std::vector<Entry> es;
    const uint64_t E = t.E, F = t.F, P = t.P, M = 4 * E;
    es.push_back({"v.patch_embd.weight", {P, P, 3, E}});
    es.push_back({"v.position_embd.weight", {E, uint64_t(t.grid * t.grid)}});
    es.push_back({"v.class_embd", {E}});
    if (!t.drop_tensor) es.push_back({"v.class_position_embd.weight", {E}});
    es.push_back({"v.pre_ln.weight", {E}}), es.push_back({"v.pre_ln.bias", {E}});
    for (int i = 0; i < t.n_layer; i++) vision_fix_detail::add_sep_qkv_bias_layer(es, i, E, F, true);
    es.push_back({"mm.1.weight", {M, M}});
    if (t.with_opt_bias) es.push_back({"mm.1.bias", {M}});
    es.push_back({"mm.2.weight", {M, uint64_t(t.proj)}});
    if (t.with_opt_bias) es.push_back({"mm.2.bias", {uint64_t(t.proj)}});

    GgufWriter w;
    w.header(es.size(), 12);
    w.kv_str("general.architecture", "clip");
    w.kv_str(t.use_vision_proj_key ? "clip.vision.projector_type" : "clip.projector_type", "inkling2v");
    w.kv_u32("clip.vision.block_count", t.n_layer);
    w.kv_u32("clip.vision.embedding_length", t.E);
    w.kv_u32("clip.vision.attention.head_count", t.heads);
    w.kv_u32("clip.vision.feed_forward_length", t.F);
    w.kv_u32("clip.vision.patch_size", t.P);
    w.kv_u32("clip.vision.projection_dim", t.proj);
    w.kv_u32("clip.vision.spatial_merge_size", 2);
    w.kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-5f);
    vision_fix_detail::write_triple(w, "clip.vision.image_mean", 0.5f);
    vision_fix_detail::write_triple(w, "clip.vision.image_std", 0.5f);
    vision_fix_detail::write_tensors(w, es, path);
}

inline void write_tiny_pixtral(const std::filesystem::path& path, const TinyTower& t = {}) {
    using vision_fix_detail::Entry;
    std::vector<Entry> es;
    const uint64_t E = t.E, F = t.F, P = t.P, M = 4 * E, D = t.proj;
    es.push_back({"v.patch_embd.weight", {P, P, 3, E}});
    es.push_back({"v.pre_ln.weight", {E}});
    if (!t.drop_tensor) es.push_back({"v.token_embd.img_break", {D}});
    for (int i = 0; i < t.n_layer; i++) {
        const std::string b = "v.blk." + std::to_string(i) + ".";
        es.push_back({b + "ln1.weight", {E}});
        es.push_back({b + "attn_q.weight", {E, E}}), es.push_back({b + "attn_k.weight", {E, E}});
        es.push_back({b + "attn_v.weight", {E, E}}), es.push_back({b + "attn_out.weight", {E, E}});
        es.push_back({b + "ln2.weight", {E}});
        es.push_back({b + "ffn_gate.weight", {E, F}}), es.push_back({b + "ffn_up.weight", {E, F}});
        es.push_back({b + "ffn_down.weight", {F, E}});
    }
    es.push_back({"mm.input_norm.weight", {E}});
    es.push_back({"mm.patch_merger.weight", {M, E}});
    es.push_back({"mm.1.weight", {E, D}});
    if (t.with_opt_bias) es.push_back({"mm.1.bias", {D}});
    es.push_back({"mm.2.weight", {D, D}});
    if (t.with_opt_bias) es.push_back({"mm.2.bias", {D}});

    GgufWriter w;
    w.header(es.size(), 13);
    w.kv_str("general.architecture", "clip");
    w.kv_str(t.use_vision_proj_key ? "clip.vision.projector_type" : "clip.projector_type", "pixtral");
    w.kv_u32("clip.vision.block_count", t.n_layer);
    w.kv_u32("clip.vision.embedding_length", t.E);
    w.kv_u32("clip.vision.attention.head_count", t.heads);
    w.kv_u32("clip.vision.feed_forward_length", t.F);
    w.kv_u32("clip.vision.patch_size", t.P);
    w.kv_u32("clip.vision.projection_dim", 16384);  // decoy matching real Pixtral GGUF (mm.2.weight gives D)
    w.kv_u32("clip.vision.spatial_merge_size", 2);
    w.kv_u32("clip.vision.preproc_image_size", 1540);
    w.kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-5f);
    vision_fix_detail::write_triple(w, "clip.vision.image_mean", 0.5f);
    vision_fix_detail::write_triple(w, "clip.vision.image_std", 0.5f);
    vision_fix_detail::write_tensors(w, es, path);
}

inline void write_tiny_nemotron_omni(const std::filesystem::path& path, const TinyTower& t = {}) {
    using vision_fix_detail::Entry;
    std::vector<Entry> es;
    const uint64_t E = t.E, F = t.F, P = t.P, M = 4 * E, I = t.mlp_inter;
    es.push_back({"v.patch_embd.weight", {P, P, 3, E}});
    es.push_back({"v.patch_embd.weight.1", {P, P, 6, E}});  // 6-ch video slice: loader must ignore it
    es.push_back({"v.position_embd.weight", {E, uint64_t(t.grid * t.grid)}});
    if (t.n_registers == 1)
        es.push_back({"v.class_embd", {E}});
    else
        es.push_back({"v.class_embd", {E, uint64_t(t.n_registers)}});
    for (int i = 0; i < t.n_layer; i++) vision_fix_detail::add_sep_qkv_bias_layer(es, i, E, F, false);
    if (!t.drop_tensor) es.push_back({"mm.model.mlp.0.weight", {M}});
    es.push_back({"mm.model.mlp.1.weight", {M, I}});
    es.push_back({"mm.model.mlp.3.weight", {I, uint64_t(t.proj)}});

    GgufWriter w;
    w.header(es.size(), 14);
    w.kv_str("general.architecture", "clip");
    w.kv_str(t.use_vision_proj_key ? "clip.vision.projector_type" : "clip.projector_type", "nemotron_omni");
    w.kv_u32("clip.vision.block_count", t.n_layer);
    w.kv_u32("clip.vision.embedding_length", t.E);
    w.kv_u32("clip.vision.attention.head_count", t.heads);
    w.kv_u32("clip.vision.feed_forward_length", t.F);
    w.kv_u32("clip.vision.patch_size", t.P);
    w.kv_u32("clip.vision.projection_dim", t.proj);
    w.kv_u32("clip.vision.projector.scale_factor", 2);
    w.kv_u32("clip.vision.image_min_pixels", 64);
    w.kv_u32("clip.vision.image_max_pixels", 4096);
    w.kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);
    vision_fix_detail::write_triple(w, "clip.vision.image_mean", 0.5f);
    vision_fix_detail::write_triple(w, "clip.vision.image_std", 0.5f);
    vision_fix_detail::write_tensors(w, es, path);
}

}  // namespace tona::test
