// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The mini Ministral 3 GGUF of the Metal tests (test_ministral3_metal.cpp, test_ministral3_stop.cpp)
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace mini_m3 {

struct BufOut {
    std::vector<uint8_t> d;
    template <class T>
    void put(T v) {
        const size_t n = d.size();
        d.resize(n + sizeof(T));
        std::memcpy(d.data() + n, &v, sizeof(T));
    }
    void str(const std::string& s) {
        put<uint64_t>(s.size());
        d.insert(d.end(), s.begin(), s.end());
    }
    void pad(size_t a) {
        while (d.size() % a) d.push_back(0);
    }
    void kv_str(const std::string& k, const std::string& v) { str(k), put<uint32_t>(8), str(v); }
    void kv_u32(const std::string& k, uint32_t v) { str(k), put<uint32_t>(4), put<uint32_t>(v); }
    void kv_f32(const std::string& k, float v) { str(k), put<uint32_t>(6), put<float>(v); }
};

struct TensorSpec {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type;  // 0 = F32, 8 = Q8_0
    std::vector<uint8_t> data;
};

inline std::vector<uint8_t> make_f32(size_t n, std::mt19937& rng, float mean, float sd) {
    std::normal_distribution<float> nd(mean, sd);
    std::vector<uint8_t> out(n * 4);
    for (size_t i = 0; i < n; i++) {
        const float v = nd(rng);
        std::memcpy(out.data() + i * 4, &v, 4);
    }
    return out;
}

inline std::vector<uint8_t> make_q8_0(size_t n, std::mt19937& rng, float sd) {
    std::normal_distribution<float> nd(0.0f, sd);
    const size_t nblk = n / 32;
    std::vector<uint8_t> out(nblk * 34);
    for (size_t b = 0; b < nblk; b++) {
        float x[32], amax = 0.0f;
        for (int i = 0; i < 32; i++) x[i] = nd(rng), amax = std::max(amax, std::fabs(x[i]));
        const float d = amax / 127.0f;
        const _Float16 dh = (_Float16)d;
        uint8_t* dst = out.data() + b * 34;
        std::memcpy(dst, &dh, 2);
        const float inv = (float)dh > 0.0f ? 1.0f / (float)dh : 0.0f;
        for (int i = 0; i < 32; i++) dst[2 + i] = (uint8_t)(int8_t)std::clamp((int)std::lround(x[i] * inv), -127, 127);
    }
    return out;
}

inline void write_mini_ministral3(const std::string& path) {
    std::mt19937 rng(42);
    const uint64_t d = 64, ff = 128, nh = 8, nkv = 2, hd = 128, vocab = 64, layers = 2;
    std::vector<TensorSpec> ts;
    auto add_f = [&](const std::string& n, std::vector<uint64_t> dm, float m, float s) {
        size_t tot = 1;
        for (uint64_t v : dm) tot *= v;
        ts.push_back({n, std::move(dm), 0, make_f32(tot, rng, m, s)});
    };
    auto add_q = [&](const std::string& n, std::vector<uint64_t> dm, float s) {
        size_t tot = 1;
        for (uint64_t v : dm) tot *= v;
        ts.push_back({n, std::move(dm), 8, make_q8_0(tot, rng, s)});
    };
    add_q("token_embd.weight", {d, vocab}, 0.25f);
    add_f("output_norm.weight", {d}, 1.0f, 0.1f);
    add_q("output.weight", {d, vocab}, 0.12f);
    for (uint32_t l = 0; l < layers; l++) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f(p + "attn_norm.weight", {d}, 1.0f, 0.1f);
        add_q(p + "attn_q.weight", {d, nh * hd}, 0.08f);
        add_q(p + "attn_k.weight", {d, nkv * hd}, 0.08f);
        add_q(p + "attn_v.weight", {d, nkv * hd}, 0.08f);
        add_q(p + "attn_output.weight", {nh * hd, d}, 0.05f);
        add_f(p + "ffn_norm.weight", {d}, 1.0f, 0.1f);
        add_q(p + "ffn_gate.weight", {d, ff}, 0.08f);
        add_q(p + "ffn_up.weight", {d, ff}, 0.08f);
        add_q(p + "ffn_down.weight", {ff, d}, 0.08f);
    }
    BufOut h;
    h.put<uint32_t>(0x46554747u);
    h.put<uint32_t>(3u);
    h.put<uint64_t>(ts.size());
    h.put<uint64_t>(15u);
    h.kv_str("general.architecture", "mistral3");
    h.kv_u32("mistral3.block_count", (uint32_t)layers);
    h.kv_u32("mistral3.embedding_length", (uint32_t)d);
    h.kv_u32("mistral3.feed_forward_length", (uint32_t)ff);
    h.kv_u32("mistral3.attention.head_count", (uint32_t)nh);
    h.kv_u32("mistral3.attention.head_count_kv", (uint32_t)nkv);
    h.kv_u32("mistral3.attention.key_length", (uint32_t)hd);
    h.kv_u32("mistral3.rope.dimension_count", (uint32_t)hd);
    h.kv_u32("mistral3.context_length", 256);
    h.kv_f32("mistral3.attention.layer_norm_rms_epsilon", 1e-5f);
    h.kv_f32("mistral3.rope.freq_base", 1e9f);
    h.kv_f32("mistral3.rope.scaling.factor", 16.0f);
    h.kv_u32("mistral3.rope.scaling.original_context_length", 16);
    h.kv_f32("mistral3.rope.scaling.yarn_beta_fast", 32.0f);
    h.kv_f32("mistral3.attention.temperature_scale", 0.1f);
    uint64_t off = 0;
    for (const auto& t : ts) {
        h.str(t.name);
        h.put<uint32_t>((uint32_t)t.dims.size());
        for (uint64_t dm : t.dims) h.put<uint64_t>(dm);
        h.put<uint32_t>(t.type);
        h.put<uint64_t>(off);
        off += (t.data.size() + 31) & ~uint64_t{31};
    }
    h.pad(32);
    std::ofstream f(path, std::ios::binary);
    f.write((const char*)h.d.data(), (std::streamsize)h.d.size());
    for (const auto& t : ts) {
        f.write((const char*)t.data.data(), (std::streamsize)t.data.size());
        const size_t pad = ((t.data.size() + 31) & ~size_t{31}) - t.data.size();
        const char z[32] = {};
        if (pad) f.write(z, (std::streamsize)pad);
    }
}

}  // namespace mini_m3
