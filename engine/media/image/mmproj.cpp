// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "media/image/mmproj.h"

#include <cmath>
#include <stdexcept>

namespace tona::vision {

namespace {

constexpr uint32_t kF32 = 0, kF16 = 1, kQ8_0 = 8, kBF16 = 30;  // ggml_type of the tower weights this loader accepts

int need_int(const Gguf& g, const std::string& key) {
    const uint64_t v = g.get_uint(key);
    if (v == 0 || v > (1u << 20)) throw std::runtime_error("mmproj: implausible value for " + key);
    return int(v);
}

void read_triple(const Gguf& g, const std::string& key, float out[3]) {
    const auto it = g.kv().find(key);
    if (it == g.kv().end()) return;  // the default of the dims (0.5) applies
    const auto* arr = std::get_if<GgufArray>(&it->second.v);
    if (!arr || arr->size() != 3) throw std::runtime_error("mmproj: " + key + " must hold 3 numbers");
    for (size_t i = 0; i < 3; i++) {
        const auto* d = std::get_if<double>(&(*arr)[i].v);
        if (!d || !std::isfinite(*d)) throw std::runtime_error("mmproj: " + key + " must hold 3 numbers");
        out[i] = float(*d);
    }
}

}  // namespace

Mmproj::Mmproj(const std::string& path) : gguf_(std::make_unique<Gguf>(path)) {
    if (gguf_->get_string("general.architecture") != "clip")
        throw std::runtime_error("mmproj: general.architecture is not clip");
    projector_ = gguf_->get_string("clip.projector_type");
    if (projector_ != "qwen3vl_merger")
        throw std::runtime_error("mmproj: projector type '" + projector_ + "' is not supported (qwen3vl_merger is)");
    read_dims();
    bind();
}

void Mmproj::read_dims() {
    const Gguf& g = *gguf_;
    dims_.n_layer = need_int(g, "clip.vision.block_count");
    dims_.n_embd = need_int(g, "clip.vision.embedding_length");
    dims_.n_head = need_int(g, "clip.vision.attention.head_count");
    dims_.n_ff = need_int(g, "clip.vision.feed_forward_length");
    dims_.patch = need_int(g, "clip.vision.patch_size");
    dims_.proj_dim = need_int(g, "clip.vision.projection_dim");
    if (g.has("clip.vision.spatial_merge_size")) dims_.merge = need_int(g, "clip.vision.spatial_merge_size");
    if (dims_.merge != 2) throw std::runtime_error("mmproj: spatial_merge_size must be 2");
    if (dims_.n_embd % dims_.n_head != 0 || dims_.head_dim() % 4 != 0)
        throw std::runtime_error("mmproj: head size does not fit the 2D rotary embedding");
    if (g.has("clip.vision.attention.layer_norm_epsilon"))
        dims_.eps = float(g.get_float("clip.vision.attention.layer_norm_epsilon"));
    read_triple(g, "clip.vision.image_mean", dims_.mean);
    read_triple(g, "clip.vision.image_std", dims_.stdev);
    for (const float s : dims_.stdev)
        if (!(s > 0)) throw std::runtime_error("mmproj: image_std must be positive");
}

const TensorInfo* Mmproj::need(const std::string& name, const std::vector<uint64_t>& dims) const {
    const TensorInfo* t = gguf_->find(name);
    if (!t) throw std::runtime_error("mmproj: tensor " + name + " is missing");
    if (t->dims != dims) throw std::runtime_error("mmproj: tensor " + name + " has an unexpected shape");
    if (t->type != kF32 && t->type != kF16 && t->type != kQ8_0 && t->type != kBF16)
        throw std::runtime_error("mmproj: tensor " + name + " is not F32, F16, BF16 or Q8_0");
    if (t->type == kQ8_0 && (dims.empty() || dims[0] % 32 != 0))
        throw std::runtime_error("mmproj: Q8_0 tensor " + name + " has width not divisible by 32");
    return t;
}

void Mmproj::bind() {
    const uint64_t E = dims_.n_embd, F = dims_.n_ff, P = dims_.patch, M = 4 * E;
    patch0 = need("v.patch_embd.weight", {P, P, 3, E});
    patch1 = need("v.patch_embd.weight.1", {P, P, 3, E});
    patch_b = need("v.patch_embd.bias", {E});
    pos = gguf_->find("v.position_embd.weight");
    if (!pos || pos->dims.size() != 2 || pos->dims[0] != E)
        throw std::runtime_error("mmproj: v.position_embd.weight is missing or has an unexpected shape");
    const auto grid = uint64_t(std::llround(std::sqrt(double(pos->dims[1]))));
    if (grid * grid != pos->dims[1]) throw std::runtime_error("mmproj: the position table is not a square grid");
    dims_.pos_grid = int(grid);
    for (int i = 0; i < dims_.n_layer; i++) {
        const std::string b = "v.blk." + std::to_string(i) + ".";
        layers_.push_back(
            {need(b + "ln1.weight", {E}), need(b + "ln1.bias", {E}), need(b + "attn_qkv.weight", {E, 3 * E}),
             need(b + "attn_qkv.bias", {3 * E}), need(b + "attn_out.weight", {E, E}), need(b + "attn_out.bias", {E}),
             need(b + "ln2.weight", {E}), need(b + "ln2.bias", {E}), need(b + "ffn_up.weight", {E, F}),
             need(b + "ffn_up.bias", {F}), need(b + "ffn_down.weight", {F, E}), need(b + "ffn_down.bias", {E})});
    }
    post_ln_w = need("v.post_ln.weight", {E});
    post_ln_b = need("v.post_ln.bias", {E});
    mm0_w = need("mm.0.weight", {M, M});
    mm0_b = need("mm.0.bias", {M});
    mm2_w = need("mm.2.weight", {M, uint64_t(dims_.proj_dim)});
    mm2_b = need("mm.2.bias", {uint64_t(dims_.proj_dim)});
}

uint64_t Mmproj::weight_bytes() const {
    uint64_t n = 0;
    for (const TensorInfo& t : gguf_->tensors()) n += t.bytes;
    return n;
}

}  // namespace tona::vision
