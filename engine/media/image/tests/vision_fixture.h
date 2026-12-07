// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// A tiny Qwen3-VL style tower as an mmproj GGUF with deterministic pseudo-random F32 weights, written by hand
// (independent of the loader under test). Shapes: 1 layer, hidden 8, 2 heads (head size 4), patch 2, merge 2, 3 x 3
// position grid.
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
    bool drop_tensor = false;  // leave out v.post_ln.bias
};

inline void write_tiny_mmproj(const std::filesystem::path& path, const TinyTower& t = {}) {
    struct Entry {
        std::string name;
        std::vector<uint64_t> dims;
    };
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
    w.kv_str("clip.projector_type", t.projector);
    w.kv_u32("clip.vision.block_count", t.n_layer);
    w.kv_u32("clip.vision.embedding_length", t.E);
    w.kv_u32("clip.vision.attention.head_count", t.heads);
    w.kv_u32("clip.vision.feed_forward_length", t.F);
    w.kv_u32("clip.vision.patch_size", t.P);
    w.kv_u32("clip.vision.projection_dim", t.proj);
    w.kv_u32("clip.vision.spatial_merge_size", 2);
    w.kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);
    for (const char* key : {"clip.vision.image_mean", "clip.vision.image_std"}) {
        w.str(key);
        w.put<uint32_t>(GgufWriter::ARR), w.put<uint32_t>(GgufWriter::F32), w.put<uint64_t>(3);
        for (int i = 0; i < 3; i++) w.put<float>(0.5f);
    }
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
#if __cplusplus >= 202302L
        const bool norm_w = e.name.contains("ln") && e.name.contains("weight");
#else
        const bool norm_w = (e.name.find("ln") != std::string::npos) && (e.name.find("weight") != std::string::npos);
#endif
        for (uint64_t i = 0; i < n; i++) {
            s = s * 1664525u + 1013904223u;
            const float r = (float(s >> 8) / float(1 << 24) - 0.5f) * 0.4f;  // [-0.2, 0.2)
            w.put<float>(norm_w ? 1.0f + r * 0.25f : r);
        }
        w.align();
    }
    w.save(path);
}

}  // namespace tona::test
