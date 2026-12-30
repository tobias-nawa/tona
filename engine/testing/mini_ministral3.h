// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// A synthetic two-layer mistral3 GGUF (head_dim 128, 8 Q and 2 KV heads, YaRN factor 16 with an original context of
// 16, llama_4_scaling beta 0.1, so a position from 16 on exercises the query temperature) for the tests of the GPU
// backends of Ministral 3.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "gguf/quant.h"

namespace tona::testing {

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
    uint32_t type;  // 0 = F32, 8 = Q8_0, 12 = Q4_K, 14 = Q6_K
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

// Random super-blocks: the bytes are free, only the half scales (d, and dmin for Q4_K) are set to a small value; the
// super-block scale sits at the start of a Q4_K block and at the end of a Q6_K block
inline std::vector<uint8_t> make_kquant(size_t blocks, size_t block_bytes, float scale, std::mt19937& rng) {
    std::vector<uint8_t> out(blocks * block_bytes);
    for (auto& v : out) v = (uint8_t)rng();
    const uint16_t h = tona::fp32_to_fp16(scale);
    for (size_t b = 0; b < blocks; b++) {
        uint8_t* blk = out.data() + b * block_bytes;
        if (block_bytes == 144)
            std::memcpy(blk, &h, 2), std::memcpy(blk + 2, &h, 2);
        else
            std::memcpy(blk + 208, &h, 2);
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
        const uint16_t dh = tona::fp32_to_fp16(d);
        uint8_t* dst = out.data() + b * 34;
        std::memcpy(dst, &dh, 2);
        const float df = tona::fp16_to_fp32(dh);
        const float inv = df > 0.0f ? 1.0f / df : 0.0f;
        for (int i = 0; i < 32; i++) dst[2 + i] = (uint8_t)(int8_t)std::clamp((int)std::lround(x[i] * inv), -127, 127);
    }
    return out;
}

// kquants: a mix of Q4_K and Q6_K weights with the widths of the real model (every K a multiple of 256), the formats
// that the decode kernels of the backends take; otherwise Q8_0 with widths of 64 and 128
inline void write_mini_ministral3(const std::string& path, bool kquants = false) {
    std::mt19937 rng(42);
    const uint64_t d = kquants ? 256 : 64, ff = kquants ? 512 : 128, nh = 8, nkv = 2, hd = 128, vocab = 64, layers = 2;
    std::vector<TensorSpec> ts;
    auto add_f = [&](const std::string& n, std::vector<uint64_t> dm, float m, float s) {
        size_t tot = 1;
        for (uint64_t v : dm) tot *= v;
        ts.push_back({n, std::move(dm), 0, make_f32(tot, rng, m, s)});
    };
    auto add_q = [&](const std::string& n, std::vector<uint64_t> dm, float s, uint32_t type = 8) {
        size_t tot = 1;
        for (uint64_t v : dm) tot *= v;
        if (kquants && type == 12)
            ts.push_back({n, std::move(dm), 12, make_kquant(tot / 256, 144, 0.0008f, rng)});
        else if (kquants && type == 14)
            ts.push_back({n, std::move(dm), 14, make_kquant(tot / 256, 210, 0.0005f, rng)});
        else
            ts.push_back({n, std::move(dm), 8, make_q8_0(tot, rng, s)});
    };
    const uint32_t q4 = 12, q6 = 14;  // GGML_TYPE_Q4_K and GGML_TYPE_Q6_K
    add_q("token_embd.weight", {d, vocab}, 0.25f);
    add_f("output_norm.weight", {d}, 1.0f, 0.1f);
    add_q("output.weight", {d, vocab}, 0.12f, q6);
    for (uint32_t l = 0; l < layers; l++) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f(p + "attn_norm.weight", {d}, 1.0f, 0.1f);
        add_q(p + "attn_q.weight", {d, nh * hd}, 0.08f, q4);
        add_q(p + "attn_k.weight", {d, nkv * hd}, 0.08f, q4);
        add_q(p + "attn_v.weight", {d, nkv * hd}, 0.08f, q6);
        add_q(p + "attn_output.weight", {nh * hd, d}, 0.05f, q4);
        add_f(p + "ffn_norm.weight", {d}, 1.0f, 0.1f);
        add_q(p + "ffn_gate.weight", {d, ff}, 0.08f, q4);
        add_q(p + "ffn_up.weight", {d, ff}, 0.08f, q4);
        add_q(p + "ffn_down.weight", {ff, d}, 0.08f, q6);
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

}  // namespace tona::testing
