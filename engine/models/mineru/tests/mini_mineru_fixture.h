// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// A tiny synthetic MinerU GGUF pair (random weights, byte-level vocabulary) for the unit tests of the loader, the
// oracle and the fast path. Same tensor names and key names as the converted real files.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "gguf/quant.h"
#include "testing/mini_gguf_builder.h"

namespace tona::mineru::test {

using tona::testing::MiniGgufBuilder;

struct MiniOptions {
    uint32_t text_type = 8;    // ggml type of the text matrices: 0 F32, 1 F16, 8 Q8_0
    uint32_t vision_type = 1;  // 0 F32, 1 F16
    int proj_dim_delta = 0;    // makes the projector output another width than the text model
    bool drop_text_tensor = false;
    int head_dim = 16;  // 16, or 64 for the CUDA text kernel (heads = width / head_dim, half as many key/value heads)
    uint64_t seed = 1;
};

struct MiniDims {
    static constexpr int kText = 64, kHeads = 4, kKvHeads = 2, kHeadDim = 16, kFf = 128, kLayers = 2;
    static constexpr int kVision = 64, kVHeads = 4, kVFf = 128, kVLayers = 2, kPatch = 14;
    static constexpr int kVocab = 262;  // 256 byte tokens + 6 special tokens
    static constexpr int kEos = 258;    // <|im_end|>
};

class Lcg {
public:
    explicit Lcg(uint64_t s) : s_(s * 6364136223846793005ULL + 1442695040888963407ULL) {}
    // uniform in [-a, a)
    float next(float a) {
        s_ = s_ * 6364136223846793005ULL + 1442695040888963407ULL;
        return (static_cast<float>((s_ >> 40) & 0xffffff) / 8388608.0f - 1.0f) * a;
    }

private:
    uint64_t s_;
};

// GPT-2 byte-to-unicode table as UTF-8 strings: printable bytes map to themselves, the rest to U+0100 and up.
inline std::vector<std::string> byte_tokens() {
    std::vector<std::string> out;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        const int c = printable ? b : 256 + n++;
        std::string s;
        if (c < 0x80) {
            s += static_cast<char>(c);
        } else {
            s += static_cast<char>(0xC0 | (c >> 6));
            s += static_cast<char>(0x80 | (c & 0x3F));
        }
        out.push_back(s);
    }
    return out;
}

inline std::vector<uint8_t> pack_matrix(const std::vector<float>& v, uint32_t type) {
    std::vector<uint8_t> raw;
    const auto put16 = [&](uint16_t x) {
        raw.push_back(static_cast<uint8_t>(x & 0xff));
        raw.push_back(static_cast<uint8_t>(x >> 8));
    };
    if (type == 0) {
        raw.resize(v.size() * 4);
        std::memcpy(raw.data(), v.data(), raw.size());
    } else if (type == 1) {
        for (float f : v) put16(fp32_to_fp16(f));
    } else {  // Q8_0: scale = absmax / 127 per block of 32, as ggml quantizes
        for (size_t b = 0; b + 32 <= v.size(); b += 32) {
            float amax = 0.0f;
            for (size_t i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(v[b + i]));
            const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
            put16(fp32_to_fp16(d));
            for (size_t i = 0; i < 32; ++i)
                raw.push_back(static_cast<uint8_t>(static_cast<int8_t>(std::lround(v[b + i] * id))));
        }
    }
    return raw;
}

struct TensorSink {
    MiniGgufBuilder& b;
    Lcg& rng;
    void matrix(const std::string& name, uint64_t in, uint64_t out, uint32_t type) {
        std::vector<float> v(in * out);
        const float a = 1.0f / std::sqrt(static_cast<float>(in));
        for (float& x : v) x = rng.next(a);
        b.tensor_raw(name, {in, out}, type, pack_matrix(v, type));
    }
    void vec(const std::string& name, uint64_t n, float base, float spread) {
        std::vector<float> v(n);
        for (float& x : v) x = base + rng.next(spread);
        b.tensor_f32(name, {n}, v);
    }
};

inline int mini_heads(int head_dim) { return MiniDims::kText / head_dim; }
inline int mini_kv_heads(int head_dim) { return std::max(1, mini_heads(head_dim) / 2); }

inline void write_text_header(MiniGgufBuilder& b, int head_dim) {
    b.kv_str("general.architecture", "qwen2vl");
    b.kv_u64("qwen2vl.block_count", MiniDims::kLayers);
    b.kv_u64("qwen2vl.context_length", 512);
    b.kv_u64("qwen2vl.embedding_length", MiniDims::kText);
    b.kv_u64("qwen2vl.feed_forward_length", MiniDims::kFf);
    b.kv_u64("qwen2vl.attention.head_count", mini_heads(head_dim));
    b.kv_u64("qwen2vl.attention.head_count_kv", mini_kv_heads(head_dim));
    b.kv_f32("qwen2vl.rope.freq_base", 10000.0f);
    b.kv_f32("qwen2vl.attention.layer_norm_rms_epsilon", 1e-6f);
    b.kv_i32_arr("qwen2vl.rope.dimension_sections", {head_dim / 8, head_dim * 3 / 16, head_dim * 3 / 16, 0});
    auto toks = byte_tokens();
    for (const char* s :
         {"<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>"}) {
        toks.emplace_back(s);
    }
    std::vector<int32_t> types(256, 1);
    types.insert(types.end(), 6, 3);
    b.kv_str("tokenizer.ggml.model", "gpt2");
    b.kv_str("tokenizer.ggml.pre", "qwen2");
    b.kv_str_arr("tokenizer.ggml.tokens", toks);
    b.kv_i32_arr("tokenizer.ggml.token_type", types);
    b.kv_str_arr("tokenizer.ggml.merges", {});
    b.kv_u64("tokenizer.ggml.eos_token_id", MiniDims::kEos);
}

inline void write_text(const std::string& path, const MiniOptions& o) {
    MiniGgufBuilder b;
    Lcg rng(o.seed);
    TensorSink t{b, rng};
    write_text_header(b, o.head_dim);
    t.matrix("token_embd.weight", MiniDims::kText, MiniDims::kVocab, o.text_type);
    t.vec("output_norm.weight", MiniDims::kText, 1.0f, 0.1f);
    const uint64_t d = MiniDims::kText, kv = static_cast<uint64_t>(mini_kv_heads(o.head_dim)) * o.head_dim;
    for (int i = 0; i < MiniDims::kLayers; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        t.vec(p + "attn_norm.weight", d, 1.0f, 0.1f);
        t.matrix(p + "attn_q.weight", d, d, o.text_type);
        t.vec(p + "attn_q.bias", d, 0.0f, 0.1f);
        t.matrix(p + "attn_k.weight", d, kv, o.text_type);
        t.vec(p + "attn_k.bias", kv, 0.0f, 0.1f);
        t.matrix(p + "attn_v.weight", d, kv, o.text_type);
        t.vec(p + "attn_v.bias", kv, 0.0f, 0.1f);
        if (!(o.drop_text_tensor && i == 1)) t.matrix(p + "attn_output.weight", d, d, o.text_type);
        t.vec(p + "ffn_norm.weight", d, 1.0f, 0.1f);
        t.matrix(p + "ffn_gate.weight", d, MiniDims::kFf, o.text_type);
        t.matrix(p + "ffn_up.weight", d, MiniDims::kFf, o.text_type);
        t.matrix(p + "ffn_down.weight", MiniDims::kFf, d, o.text_type);
    }
    b.write(path);
}

inline void write_vision_layer(TensorSink& t, int i, uint32_t type) {
    const uint64_t d = MiniDims::kVision, ff = MiniDims::kVFf;
    const std::string p = "v.blk." + std::to_string(i) + ".";
    t.vec(p + "ln1.weight", d, 1.0f, 0.1f);
    t.vec(p + "ln1.bias", d, 0.0f, 0.1f);
    for (const char* n : {"attn_q", "attn_k", "attn_v", "attn_out"}) {
        t.matrix(p + n + ".weight", d, d, type);
        t.vec(p + n + ".bias", d, 0.0f, 0.1f);
    }
    t.vec(p + "ln2.weight", d, 1.0f, 0.1f);
    t.vec(p + "ln2.bias", d, 0.0f, 0.1f);
    t.matrix(p + "ffn_up.weight", d, ff, type);
    t.vec(p + "ffn_up.bias", ff, 0.0f, 0.1f);
    t.matrix(p + "ffn_down.weight", ff, d, type);
    t.vec(p + "ffn_down.bias", d, 0.0f, 0.1f);
}

inline void write_vision(const std::string& path, const MiniOptions& o) {
    MiniGgufBuilder b;
    Lcg rng(o.seed + 100);
    TensorSink t{b, rng};
    const uint64_t d = MiniDims::kVision, merged = d * 4;
    const uint64_t proj = MiniDims::kText + static_cast<uint64_t>(o.proj_dim_delta);
    b.kv_str("general.architecture", "clip");
    b.kv_str("clip.projector_type", "qwen2vl_merger");
    b.kv_u64("clip.vision.block_count", MiniDims::kVLayers);
    b.kv_u64("clip.vision.embedding_length", d);
    b.kv_u64("clip.vision.feed_forward_length", proj);
    b.kv_u64("clip.vision.attention.head_count", MiniDims::kVHeads);
    b.kv_u64("clip.vision.patch_size", MiniDims::kPatch);
    b.kv_u64("clip.vision.projection_dim", proj);
    b.kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);
    b.kv_f64_arr("clip.vision.image_mean", {0.48145466, 0.4578275, 0.40821073});
    b.kv_f64_arr("clip.vision.image_std", {0.26862954, 0.26130258, 0.27577711});
    for (int s = 0; s < 2; ++s) {
        std::vector<float> w(static_cast<size_t>(MiniDims::kPatch) * MiniDims::kPatch * 3 * d);
        for (float& x : w) x = rng.next(0.05f);
        b.tensor_raw(s == 0 ? "v.patch_embd.weight" : "v.patch_embd.weight.1",
                     {MiniDims::kPatch, MiniDims::kPatch, 3, d}, o.vision_type, pack_matrix(w, o.vision_type));
    }
    for (int i = 0; i < MiniDims::kVLayers; ++i) write_vision_layer(t, i, o.vision_type);
    t.vec("v.post_ln.weight", d, 1.0f, 0.1f);
    t.vec("v.post_ln.bias", d, 0.0f, 0.1f);
    t.matrix("mm.0.weight", merged, merged, o.vision_type);
    t.vec("mm.0.bias", merged, 0.0f, 0.1f);
    t.matrix("mm.2.weight", merged, proj, o.vision_type);
    t.vec("mm.2.bias", proj, 0.0f, 0.1f);
    b.write(path);
}

}  // namespace tona::mineru::test
