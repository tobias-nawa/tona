// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/mineru/hparams.h"

#include <cmath>
#include <stdexcept>
#include <string>

#include "gguf/validate.h"

namespace tona::mineru {

namespace {

using namespace gguf_check;

constexpr uint32_t kF32 = 0, kF16 = 1, kQ8_0 = 8;  // ggml_type ids

// Upper bounds far above the real model (width 1280, 32 blocks, 151936 tokens) so that a corrupt header cannot make
// the loader allocate or loop without limit.
constexpr int kMaxLayers = 256;
constexpr int kMaxWidth = 16384;
constexpr int kMaxFf = 65536;
constexpr int kMaxHeads = 256;
constexpr int kMaxVocab = 1 << 20;
constexpr int kMaxCtx = 1 << 20;

[[noreturn]] void fail(const std::string& file_kind, const std::string& what) {
    throw std::runtime_error("MinerU " + file_kind + " file: " + what);
}

void expect_string(const Gguf& g, const char* kind, const char* key, const char* want) {
    if (!g.has(key)) fail(kind, std::string("the key '") + key + "' is missing");
    const std::string got = g.get_string(key);
    if (got != want) {
        fail(kind, std::string("'") + key + "' is '" + got + "', expected '" + want + "'");
    }
}

int req_int(const Gguf& g, const char* kind, const char* key, int lo, int hi) {
    if (!g.has(key)) fail(kind, std::string("the key '") + key + "' is missing");
    const int v = get_checked_int_or(g, kind, key, -1);
    if (!is_in_range(v, lo, hi)) fail(kind, std::string("'") + key + "' is " + std::to_string(v) + ", out of range");
    return v;
}

float req_float(const Gguf& g, const char* kind, const char* key, float lo, float hi) {
    if (!g.has(key)) fail(kind, std::string("the key '") + key + "' is missing");
    const float v = get_float_or(g, key, std::nanf(""));
    if (!is_finite_in(v, lo, hi)) fail(kind, std::string("'") + key + "' is out of range");
    return v;
}

const TensorInfo* matrix(const Gguf& g, const char* kind, const std::string& name, uint64_t in_dim, uint64_t out_dim) {
    const TensorInfo* t = g.find(name);
    if (!t) fail(kind, "tensor '" + name + "' is missing");
    if (t->dims.size() != 2 || t->dims[0] != in_dim || t->dims[1] != out_dim) {
        fail(kind, "tensor '" + name + "' has an unexpected shape");
    }
    if (t->type != kF32 && t->type != kF16 && t->type != kQ8_0) {
        const GgmlTypeInfo* ti = ggml_type_info(t->type);
        fail(kind, "tensor '" + name + "' is stored as " + (ti ? ti->name : "an unknown type") +
                       "; the engine reads Q8_0, F16 and F32");
    }
    return t;
}

const TensorInfo* vec(const Gguf& g, const char* kind, const std::string& name, uint64_t n) {
    const TensorInfo* t = g.find(name);
    if (!t) fail(kind, "tensor '" + name + "' is missing");
    if (t->type != kF32 || t->dims.size() != 1 || t->dims[0] != n) {
        fail(kind, "tensor '" + name + "' must be an F32 vector of " + std::to_string(n));
    }
    return t;
}

void read_rope_sections(const Gguf& g, TextHparams& h) {
    constexpr const char* kKind = "text model";
    const auto sec = get_checked_i32_array_or(g, kKind, "qwen2vl.rope.dimension_sections");
    if (sec.size() < 3) fail(kKind, "'qwen2vl.rope.dimension_sections' needs three entries");
    for (size_t i = 0; i < 3; ++i) {
        if (sec[i] <= 0 || sec[i] > h.head_dim) fail(kKind, "a rope section is out of range");
        h.mrope_sections[i] = sec[i];
    }
    if (sec.size() > 3 && sec[3] != 0) fail(kKind, "a fourth rope section is not supported");
    if (h.mrope_sections[0] + h.mrope_sections[1] + h.mrope_sections[2] != h.head_dim / 2) {
        fail(kKind, "the rope sections do not add up to half the head size");
    }
}

void read_vocab(const Gguf& g, TextHparams& h) {
    constexpr const char* kKind = "text model";
    const TensorInfo* emb = g.find("token_embd.weight");
    if (!emb || emb->dims.size() != 2) fail(kKind, "tensor 'token_embd.weight' is missing");
    h.n_vocab = static_cast<int>(emb->dims[1]);
    if (emb->dims[0] != static_cast<uint64_t>(h.n_embd) || !is_in_range(h.n_vocab, 1, kMaxVocab)) {
        fail(kKind, "tensor 'token_embd.weight' has an unexpected shape");
    }
    if (g.has("output.weight")) fail(kKind, "has a separate output matrix; the engine reads tied embeddings only");
    if (get_str_array_or(g, "tokenizer.ggml.tokens").size() != static_cast<size_t>(h.n_vocab)) {
        fail(kKind, "the vocabulary size does not match the embedding matrix");
    }
}

void read_float3(const Gguf& g, const char* kind, const char* key, std::array<float, 3>& out) {
    const auto it = g.kv().find(key);
    const auto* arr = it == g.kv().end() ? nullptr : std::get_if<GgufArray>(&it->second.v);
    if (!arr || arr->size() != 3) fail(kind, std::string("'") + key + "' needs three numbers");
    for (size_t i = 0; i < 3; ++i) {
        const auto* d = std::get_if<double>(&(*arr)[i].v);
        if (!d || !std::isfinite(*d) || *d <= 0.0 || *d >= 10.0) fail(kind, std::string("'") + key + "' is invalid");
        out[i] = static_cast<float>(*d);
    }
}

}  // namespace

TextHparams read_text_hparams(const Gguf& g) {
    constexpr const char* kKind = "text model";
    if (!g.has("general.architecture")) fail(kKind, "has no general.architecture");
    const std::string arch = g.get_string("general.architecture");
    if (arch == "clip") fail(kKind, "is a vision projector; pass the text model first and the projector second");
    if (arch != "qwen2vl") fail(kKind, "architecture is '" + arch + "', expected 'qwen2vl'");

    TextHparams h;
    h.n_layer = req_int(g, kKind, "qwen2vl.block_count", 1, kMaxLayers);
    h.n_embd = req_int(g, kKind, "qwen2vl.embedding_length", 1, kMaxWidth);
    h.n_ff = req_int(g, kKind, "qwen2vl.feed_forward_length", 1, kMaxFf);
    h.n_head = req_int(g, kKind, "qwen2vl.attention.head_count", 1, kMaxHeads);
    h.n_head_kv = req_int(g, kKind, "qwen2vl.attention.head_count_kv", 1, kMaxHeads);
    h.n_ctx = req_int(g, kKind, "qwen2vl.context_length", 1, kMaxCtx);
    h.rms_eps = req_float(g, kKind, "qwen2vl.attention.layer_norm_rms_epsilon", 1e-12f, 1.0f);
    h.rope_base = req_float(g, kKind, "qwen2vl.rope.freq_base", 1.0f, 1e12f);
    if (h.n_embd % h.n_head != 0 || h.n_head % h.n_head_kv != 0) fail(kKind, "head counts do not divide the width");
    h.head_dim = h.n_embd / h.n_head;
    if (h.head_dim % 2 != 0) fail(kKind, "the head size must be even for rotary positions");

    read_rope_sections(g, h);
    read_vocab(g, h);
    return h;
}

VisionHparams read_vision_hparams(const Gguf& g) {
    constexpr const char* kKind = "vision projector";
    if (!g.has("general.architecture")) fail(kKind, "has no general.architecture");
    const std::string arch = g.get_string("general.architecture");
    if (arch == "qwen2vl") fail(kKind, "is a text model; pass the text model first and the projector second");
    if (arch != "clip") fail(kKind, "architecture is '" + arch + "', expected 'clip'");
    expect_string(g, kKind, "clip.projector_type", "qwen2vl_merger");

    VisionHparams h;
    h.n_layer = req_int(g, kKind, "clip.vision.block_count", 1, kMaxLayers);
    h.n_embd = req_int(g, kKind, "clip.vision.embedding_length", 1, kMaxWidth);
    h.n_head = req_int(g, kKind, "clip.vision.attention.head_count", 1, kMaxHeads);
    h.patch = req_int(g, kKind, "clip.vision.patch_size", 1, 256);
    h.proj_dim = req_int(g, kKind, "clip.vision.projection_dim", 1, kMaxWidth);
    h.ln_eps = req_float(g, kKind, "clip.vision.attention.layer_norm_epsilon", 1e-12f, 1.0f);
    // The key named feed_forward_length holds 896 in this file while the blocks are 4 x 1280 wide: the tensors say
    // which is true, so the width is read from them below.
    if (h.n_embd % h.n_head != 0) fail(kKind, "head count does not divide the width");
    h.head_dim = h.n_embd / h.n_head;
    if (h.head_dim % 4 != 0) fail(kKind, "the head size must divide by 4 for the 2D rotary positions");

    const TensorInfo* up = g.find("v.blk.0.ffn_up.weight");
    if (!up || up->dims.size() != 2) fail(kKind, "tensor 'v.blk.0.ffn_up.weight' is missing");
    h.n_ff = static_cast<int>(up->dims[1]);
    if (!is_in_range(h.n_ff, 1, kMaxFf)) fail(kKind, "the feed-forward width is out of range");

    read_float3(g, kKind, "clip.vision.image_mean", h.mean);
    read_float3(g, kKind, "clip.vision.image_std", h.stddev);
    return h;
}

void check_pair(const TextHparams& t, const VisionHparams& v) {
    if (v.proj_dim != t.n_embd) {
        throw std::runtime_error("MinerU files do not belong together: the vision projector outputs width " +
                                 std::to_string(v.proj_dim) + " but the text model has width " +
                                 std::to_string(t.n_embd));
    }
}

TextWeights bind_text(const Gguf& g, const TextHparams& h) {
    constexpr const char* kKind = "text model";
    const uint64_t d = h.n_embd, kv = static_cast<uint64_t>(h.n_head_kv) * h.head_dim;
    TextWeights w;
    w.tok_embd = matrix(g, kKind, "token_embd.weight", d, h.n_vocab);
    w.out_norm = vec(g, kKind, "output_norm.weight", d);
    for (int i = 0; i < h.n_layer; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        TextLayerWeights l;
        l.attn_norm = vec(g, kKind, p + "attn_norm.weight", d);
        l.q = matrix(g, kKind, p + "attn_q.weight", d, d);
        l.q_bias = vec(g, kKind, p + "attn_q.bias", d);
        l.k = matrix(g, kKind, p + "attn_k.weight", d, kv);
        l.k_bias = vec(g, kKind, p + "attn_k.bias", kv);
        l.v = matrix(g, kKind, p + "attn_v.weight", d, kv);
        l.v_bias = vec(g, kKind, p + "attn_v.bias", kv);
        l.o = matrix(g, kKind, p + "attn_output.weight", d, d);
        l.ffn_norm = vec(g, kKind, p + "ffn_norm.weight", d);
        l.gate = matrix(g, kKind, p + "ffn_gate.weight", d, h.n_ff);
        l.up = matrix(g, kKind, p + "ffn_up.weight", d, h.n_ff);
        l.down = matrix(g, kKind, p + "ffn_down.weight", h.n_ff, d);
        w.layers.push_back(l);
    }
    return w;
}

VisionWeights bind_vision(const Gguf& g, const VisionHparams& h) {
    constexpr const char* kKind = "vision projector";
    const uint64_t d = h.n_embd, ff = h.n_ff;
    const uint64_t merged = d * h.merge * h.merge;
    VisionWeights w;
    const char* patch_names[2] = {"v.patch_embd.weight", "v.patch_embd.weight.1"};
    for (size_t i = 0; i < 2; ++i) {
        const TensorInfo* t = g.find(patch_names[i]);
        if (!t) fail(kKind, std::string("tensor '") + patch_names[i] + "' is missing");
        if (t->dims.size() != 4 || t->dims[0] != static_cast<uint64_t>(h.patch) ||
            t->dims[1] != static_cast<uint64_t>(h.patch) || t->dims[2] != 3 || t->dims[3] != d) {
            fail(kKind, std::string("tensor '") + patch_names[i] + "' has an unexpected shape");
        }
        if (t->type != kF32 && t->type != kF16) fail(kKind, "the patch kernels must be F16 or F32");
        w.patch_embd[i] = t;
    }
    for (int i = 0; i < h.n_layer; ++i) {
        const std::string p = "v.blk." + std::to_string(i) + ".";
        VisionLayerWeights l;
        l.ln1_w = vec(g, kKind, p + "ln1.weight", d);
        l.ln1_b = vec(g, kKind, p + "ln1.bias", d);
        l.q = matrix(g, kKind, p + "attn_q.weight", d, d);
        l.q_b = vec(g, kKind, p + "attn_q.bias", d);
        l.k = matrix(g, kKind, p + "attn_k.weight", d, d);
        l.k_b = vec(g, kKind, p + "attn_k.bias", d);
        l.v = matrix(g, kKind, p + "attn_v.weight", d, d);
        l.v_b = vec(g, kKind, p + "attn_v.bias", d);
        l.out = matrix(g, kKind, p + "attn_out.weight", d, d);
        l.out_b = vec(g, kKind, p + "attn_out.bias", d);
        l.ln2_w = vec(g, kKind, p + "ln2.weight", d);
        l.ln2_b = vec(g, kKind, p + "ln2.bias", d);
        l.up = matrix(g, kKind, p + "ffn_up.weight", d, ff);
        l.up_b = vec(g, kKind, p + "ffn_up.bias", ff);
        l.down = matrix(g, kKind, p + "ffn_down.weight", ff, d);
        l.down_b = vec(g, kKind, p + "ffn_down.bias", d);
        w.layers.push_back(l);
    }
    w.post_ln_w = vec(g, kKind, "v.post_ln.weight", d);
    w.post_ln_b = vec(g, kKind, "v.post_ln.bias", d);
    w.mm0_w = matrix(g, kKind, "mm.0.weight", merged, merged);
    w.mm0_b = vec(g, kKind, "mm.0.bias", merged);
    w.mm2_w = matrix(g, kKind, "mm.2.weight", merged, h.proj_dim);
    w.mm2_b = vec(g, kKind, "mm.2.bias", h.proj_dim);
    return w;
}

}  // namespace tona::mineru
