// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The mini looped Inkling2 GGUF of the Metal tests (test_inkling2_metal.cpp, test_inkling2_stop.cpp): 8 layers, local
// and global, dynamic conv, 3 core passes, a non-empty bank, depth attention, SITU MoE, softcap, padded vocab.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace mini_ink {

struct BufOut {
    std::vector<uint8_t> d;
    template <typename T>
    void put(T v) {
        const size_t n = d.size();
        d.resize(n + sizeof(T));
        std::memcpy(d.data() + n, &v, sizeof(T));
    }
    void str(const std::string& s) {
        put<uint64_t>(s.size());
        d.insert(d.end(), s.begin(), s.end());
    }
    void kv_u32(const std::string& k, uint32_t v) { str(k), put<uint32_t>(4), put<uint32_t>(v); }
    void kv_f32(const std::string& k, float v) { str(k), put<uint32_t>(6), put<float>(v); }
    void kv_bool(const std::string& k, bool v) { str(k), put<uint32_t>(7), put<uint8_t>(v ? 1 : 0); }
    void kv_str(const std::string& k, const std::string& v) { str(k), put<uint32_t>(8), str(v); }
    void kv_i32_arr(const std::string& k, const std::vector<int32_t>& a) {
        str(k), put<uint32_t>(9), put<uint32_t>(5), put<uint64_t>(a.size());
        for (int32_t v : a) put<int32_t>(v);
    }
    void pad(size_t a) {
        while (d.size() % a) d.push_back(0);
    }
};

struct TensorSpec {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type;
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
        const _Float16 dh = (_Float16)(amax / 127.0f);
        uint8_t* dst = out.data() + b * 34;
        std::memcpy(dst, &dh, 2);
        const float inv = (float)dh > 0.0f ? 1.0f / (float)dh : 0.0f;
        for (int i = 0; i < 32; i++) dst[2 + i] = (uint8_t)(int8_t)std::clamp((int)std::lround(x[i] * inv), -127, 127);
    }
    return out;
}

constexpr uint64_t D = 64, VOCAB = 64, REAL = 58, NH = 6, NKV = 2, HD = 128, WIN = 16, REL = 16, CONV = 4;
constexpr uint64_t E = 8, FF = 64, RANK = 32, LAYERS = 8;

inline void add_layer(std::vector<TensorSpec>& ts, uint32_t l, bool local, bool core, std::mt19937& rng) {
    const std::string p = "blk." + std::to_string(l) + ".";
    const uint64_t qd = NH * HD, kv = NKV * HD;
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
    add_q(p + "attn_q.weight", {D, qd}, 0.08f);
    add_q(p + "attn_k.weight", {D, kv}, 0.08f);
    add_q(p + "attn_v.weight", {D, kv}, 0.08f);
    add_q(p + "attn_output.weight", {qd, D}, 0.05f);
    add_q(p + "attn_gate.weight", {D, qd}, 0.08f);
    add_f(p + "attn_q_clip.weight", {HD, NH}, 1.0f, 0.1f);
    add_q(p + "attn_sink_proj.weight", {D, NH}, 0.08f);
    add_q(p + "attn_rel.weight", {D, REL * NH}, 0.08f);
    add_f(p + "attn_rel_bias.weight", {REL, WIN}, 0.0f, 0.15f);
    add_f(p + "attn_rel_clip.weight", {REL, NH}, 1.0f, 0.1f);
    add_f(p + "attn_k_conv.weight", {CONV, kv}, 0.0f, 0.2f);
    add_f(p + "attn_v_conv.weight", {CONV, kv}, 0.0f, 0.2f);
    add_f(p + "attn_post_conv.weight", {CONV, D}, 0.0f, 0.2f);
    add_f(p + "ffn_post_conv.weight", {CONV, D}, 0.0f, 0.2f);
    if (local) {
        add_f(p + "attn_norm.weight", {D}, 1.0f, 0.1f);
    } else {
        add_f(p + "attn_q_inp_norm.weight", {D}, 1.0f, 0.1f);
        add_f(p + "attn_k_inp_norm.weight", {D}, 1.0f, 0.1f);
        add_f(p + "attn_v_inp_norm.weight", {D}, 1.0f, 0.1f);
        add_q(p + "attn_k_conv_proj.weight", {D, CONV * NKV}, 0.1f);
        add_q(p + "attn_v_conv_proj.weight", {D, CONV * NKV}, 0.1f);
    }
    if (l > 0)
        add_f(p + "attn_res_query.weight", local ? std::vector<uint64_t>{D} : std::vector<uint64_t>{D, 3}, 0, 0.1f);
    add_f(p + "ffn_res_query.weight", {D}, 0.0f, 0.1f);
    add_f(p + "ffn_norm.weight", {D}, 1.0f, 0.1f);
    add_q(p + "ffn_gate_inp.weight", {D, E}, 0.2f);
    add_f(p + "exp_probs_b.bias", {E}, 0.0f, 0.15f);
    add_q(p + "ffn_gate_up_exps.weight", {D, 2 * FF, E}, 0.08f);
    add_q(p + "ffn_down_exps.weight", {FF, D, E}, 0.08f);
    if (!core) return;
    add_f(p + "loop_msg_query.weight", {D, 4}, 0.0f, 0.1f);
    for (const char* c : {"q", "k", "v", "ffn"}) {
        const std::string n = p + "loop_" + c + "_ctrl_";
        add_q(n + "down.weight", {2 * D, RANK}, 0.08f);
        add_q(n + "gain.weight", {RANK, D}, 0.08f);
        add_q(n + "forget.weight", {RANK, D}, 0.08f);
    }
}

inline void write_mini_inkling(const std::string& path) {
    std::mt19937 rng(42);
    std::vector<TensorSpec> ts;
    ts.push_back({"token_embd.weight", {D, VOCAB}, 8, make_q8_0(D * VOCAB, rng, 0.25f)});
    ts.push_back({"token_embd_norm.weight", {D}, 0, make_f32(D, rng, 1.0f, 0.1f)});
    ts.push_back({"output_norm.weight", {D}, 0, make_f32(D, rng, 1.0f, 0.1f)});
    ts.push_back({"output_res_query.weight", {D}, 0, make_f32(D, rng, 0.0f, 0.1f)});
    ts.push_back({"output.weight", {D, VOCAB}, 8, make_q8_0(D * VOCAB, rng, 0.15f)});
    const std::vector<int32_t> pat = {1, 0, 1, 0, 1, 0, 1, 0};
    for (uint32_t l = 0; l < LAYERS; l++) add_layer(ts, l, pat[l] != 0, l >= 2 && l < 6, rng);

    BufOut kv;
    const std::string a = "inkling2_loop.";
    kv.kv_str("general.architecture", "inkling2_loop");
    kv.kv_u32(a + "block_count", LAYERS);
    kv.kv_u32(a + "context_length", 512);
    kv.kv_u32(a + "embedding_length", D);
    kv.kv_i32_arr(a + "attention.head_count", std::vector<int32_t>(LAYERS, NH));
    kv.kv_i32_arr(a + "attention.head_count_kv", std::vector<int32_t>(LAYERS, NKV));
    kv.kv_f32(a + "attention.layer_norm_rms_epsilon", 1e-6f);
    kv.kv_u32(a + "attention.key_length", HD);
    kv.kv_u32(a + "attention.value_length", HD);
    kv.kv_u32(a + "attention.key_length_swa", HD);
    kv.kv_u32(a + "attention.value_length_swa", HD);
    kv.kv_u32(a + "expert_count", E);
    kv.kv_u32(a + "expert_used_count", 2);
    kv.kv_u32(a + "expert_feed_forward_length", FF);
    kv.kv_u32(a + "vocab_size", VOCAB);
    kv.kv_u32(a + "vocab_size_unpadded", REAL);
    kv.kv_u32(a + "rope.dimension_count", 0);
    kv.kv_u32(a + "attention.sliding_window", WIN);
    kv.kv_i32_arr(a + "attention.sliding_window_pattern", pat);
    kv.kv_u32(a + "shortconv.l_cache", CONV);
    kv.kv_f32(a + "expert_weights_scale", 8.0f);
    kv.kv_f32(a + "activation.situ_beta", 4.0f);
    kv.kv_f32(a + "activation.situ_linear_beta", 25.0f);
    kv.kv_u32(a + "attn_res.block_size", 2);
    kv.kv_f32(a + "final_logit_softcapping", 30.0f);
    kv.kv_u32(a + "attention.relative_length", REL);
    kv.kv_u32(a + "attention.relative_extent", WIN);
    kv.kv_f32(a + "attention.qk_clip", 22.6f);
    kv.kv_f32(a + "attention.relative_clip", 8.0f);
    kv.kv_u32(a + "attention.log_scale_floor", 8);
    kv.kv_f32(a + "attention.log_scale_alpha", 0.1f);
    kv.kv_u32(a + "loop.start", 2);
    kv.kv_u32(a + "loop.end", 6);
    kv.kv_u32(a + "loop.count", 3);
    kv.kv_u32(a + "loop.gate_rank", RANK);
    kv.kv_bool(a + "loop.varying", false);
    kv.kv_u32("general.quantization_version", 2);

    BufOut out;
    out.d.insert(out.d.end(), {'G', 'G', 'U', 'F'});
    out.put<uint32_t>(3);
    out.put<uint64_t>(ts.size());
    out.put<uint64_t>(37);
    out.d.insert(out.d.end(), kv.d.begin(), kv.d.end());
    uint64_t off = 0;
    for (const TensorSpec& t : ts) {
        out.str(t.name);
        out.put<uint32_t>((uint32_t)t.dims.size());
        for (uint64_t dm : t.dims) out.put<uint64_t>(dm);
        out.put<uint32_t>(t.type);
        out.put<uint64_t>(off);
        off = (off + t.data.size() + 31) / 32 * 32;
    }
    out.pad(32);
    const size_t base = out.d.size();
    for (const TensorSpec& t : ts) {
        out.d.insert(out.d.end(), t.data.begin(), t.data.end());
        while ((out.d.size() - base) % 32) out.d.push_back(0);
    }
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(out.d.data()), (std::streamsize)out.d.size());
}

inline int argmax(const float* v, size_t n) { return (int)(std::max_element(v, v + n) - v); }

}  // namespace mini_ink
