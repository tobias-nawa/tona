// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Tiny synthetic Qwen3-Embedding Q8_0 GGUF for host unit tests (model loading, CPU reference, /v1/embeddings route).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include "gguf/quant.h"
#include "models/qwen3_embed/q8.h"
#include "testing/test_support.h"

namespace tona::test::embed {

constexpr uint32_t kD = 32;
constexpr uint32_t kFF = 32;
constexpr uint32_t kHeads = 2;
constexpr uint32_t kKvHeads = 1;
constexpr uint32_t kHeadDim = 16;
constexpr uint32_t kLayers = 1;
constexpr uint32_t kEosId = 100;

struct Vocab {
    std::vector<std::string> tokens;
    std::vector<int32_t> types;
};

// Minimal byte-level GPT-2 vocabulary covering printable ASCII, whitespace, and control markers (e.g. <|im_start|>).
inline Vocab make_vocab() {
    Vocab v;
    // GPT-2 byte map: printable ASCII 0x21..0x7E map to themselves; space (0x20) maps to U+0120 ("Ġ" = 0xC4 0xA0)
    for (int b = 0x21; b <= 0x7E; b++) {
        v.tokens.emplace_back(1, static_cast<char>(b));
        v.types.push_back(1);
    }
    v.tokens.emplace_back("\xC4\xA0");  // space
    v.types.push_back(1);
    v.tokens.emplace_back("\xC4\x8A");  // newline
    v.types.push_back(1);
    while (v.tokens.size() < kEosId) {
        v.tokens.push_back("tok_" + std::to_string(v.tokens.size()));
        v.types.push_back(1);
    }
    v.tokens.emplace_back("<|endoftext|>");  // kEosId = 100
    v.types.push_back(3);
    v.tokens.emplace_back("<|im_start|>");  // 101
    v.types.push_back(3);
    v.tokens.emplace_back("</think>");  // 102
    v.types.push_back(4);
    return v;
}

inline std::vector<uint8_t> make_q8_matrix(uint64_t cols, uint64_t rows, uint32_t seed) {
    const uint64_t nb = cols / qwen3_embed::kBlock;
    std::vector<qwen3_embed::BlockQ8> blocks((size_t)(rows * nb));
    uint64_t s = 0x9E3779B97F4A7C15ull ^ seed;
    for (size_t i = 0; i < blocks.size(); i++) {
        blocks[i].d = fp32_to_fp16(0.02f);
        for (int j = 0; j < qwen3_embed::kBlock; j++) {
            s = s * 6364136223846793005ull + 1442695040888963407ull;
            blocks[i].qs[j] = static_cast<int8_t>((int)(s >> 56) - 128);
        }
    }
    std::vector<uint8_t> raw(blocks.size() * sizeof(qwen3_embed::BlockQ8));
    std::memcpy(raw.data(), blocks.data(), raw.size());
    return raw;
}

inline std::vector<uint8_t> make_f32_ones(uint64_t n) {
    std::vector<float> v((size_t)n, 1.0f);
    std::vector<uint8_t> raw(v.size() * sizeof(float));
    std::memcpy(raw.data(), v.data(), raw.size());
    return raw;
}

inline std::string write_tiny_qwen3_embed(const TempDir& dir, const std::string& filename = "tiny-qwen3-embed.gguf",
                                          const std::string& name = "Qwen3-Embedding-Tiny",
                                          const std::string& f16_tensor = "") {
    const Vocab voc = make_vocab();
    const uint64_t vocab_n = voc.tokens.size();
    struct Spec {
        std::string name;
        std::vector<uint64_t> dims;
        uint32_t type;
        std::vector<uint8_t> data;
    };
    std::vector<Spec> specs;
    specs.push_back({"token_embd.weight", {kD, vocab_n}, 8, make_q8_matrix(kD, vocab_n, 1)});
    specs.push_back({"output_norm.weight", {kD}, 0, make_f32_ones(kD)});
    const uint64_t q_dim = uint64_t(kHeads) * kHeadDim;
    const uint64_t kv_dim = uint64_t(kKvHeads) * kHeadDim;
    for (uint32_t l = 0; l < kLayers; l++) {
        const std::string p = "blk." + std::to_string(l) + ".";
        specs.push_back({p + "attn_norm.weight", {kD}, 0, make_f32_ones(kD)});
        specs.push_back({p + "ffn_norm.weight", {kD}, 0, make_f32_ones(kD)});
        specs.push_back({p + "attn_q.weight", {kD, q_dim}, 8, make_q8_matrix(kD, q_dim, 10 + l)});
        specs.push_back({p + "attn_k.weight", {kD, kv_dim}, 8, make_q8_matrix(kD, kv_dim, 20 + l)});
        specs.push_back({p + "attn_v.weight", {kD, kv_dim}, 8, make_q8_matrix(kD, kv_dim, 30 + l)});
        specs.push_back({p + "attn_output.weight", {q_dim, kD}, 8, make_q8_matrix(q_dim, kD, 40 + l)});
        specs.push_back({p + "attn_q_norm.weight", {kHeadDim}, 0, make_f32_ones(kHeadDim)});
        specs.push_back({p + "attn_k_norm.weight", {kHeadDim}, 0, make_f32_ones(kHeadDim)});
        specs.push_back({p + "ffn_gate.weight", {kD, kFF}, 8, make_q8_matrix(kD, kFF, 50 + l)});
        specs.push_back({p + "ffn_up.weight", {kD, kFF}, 8, make_q8_matrix(kD, kFF, 60 + l)});
        specs.push_back({p + "ffn_down.weight", {kFF, kD}, 8, make_q8_matrix(kFF, kD, 70 + l)});
    }
    if (!f16_tensor.empty()) {
        for (Spec& s : specs) {
            if (s.name != f16_tensor) continue;
            uint64_t n = 1;
            for (const uint64_t dm : s.dims) n *= dm;
            s.type = 1;  // GGML_TYPE_F16
            s.data.assign((size_t)(n * 2), 0);
        }
    }
    GgufWriter w;
    const uint64_t n_kv = name.empty() ? 19 : 20;
    w.header(specs.size(), n_kv);
    w.kv_str("general.architecture", "qwen3");
    if (!name.empty()) w.kv_str("general.name", name);
    w.kv_u32("qwen3.pooling_type", 3);
    w.kv_u32("qwen3.embedding_length", kD);
    w.kv_u32("qwen3.block_count", kLayers);
    w.kv_u32("qwen3.attention.head_count", kHeads);
    w.kv_u32("qwen3.attention.head_count_kv", kKvHeads);
    w.kv_u32("qwen3.attention.key_length", kHeadDim);
    w.kv_u32("qwen3.attention.value_length", kHeadDim);
    w.kv_u32("qwen3.feed_forward_length", kFF);
    w.kv_u32("qwen3.context_length", 8192);
    w.kv_f32("qwen3.rope.freq_base", 1000000.0f);
    w.kv_f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
    w.kv_str("tokenizer.ggml.model", "gpt2");
    w.kv_str("tokenizer.ggml.pre", "qwen2");
    w.kv_arr_str("tokenizer.ggml.tokens", voc.tokens);
    w.kv_arr_i32("tokenizer.ggml.token_type", voc.types);
    w.kv_arr_str("tokenizer.ggml.merges", {});
    w.kv_bool("tokenizer.ggml.add_eos_token", true);
    w.kv_u32("tokenizer.ggml.eos_token_id", kEosId);

    uint64_t off = 0;
    for (const auto& s : specs) {
        w.tensor(s.name, s.dims, s.type, off);
        off = (off + s.data.size() + 31) / 32 * 32;
    }
    w.align(32);
    const size_t data_base = w.b.size();
    uint64_t cur = 0;
    for (const auto& s : specs) {
        w.b.resize(data_base + (size_t)cur, 0);
        w.b.insert(w.b.end(), s.data.begin(), s.data.end());
        cur = (cur + s.data.size() + 31) / 32 * 32;
    }
    const auto path = dir.path() / filename;
    w.save(path);
    return path.string();
}

}  // namespace tona::test::embed
