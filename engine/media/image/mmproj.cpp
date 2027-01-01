// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "media/image/mmproj.h"

#include <cmath>
#include <stdexcept>

namespace tona::vision {

namespace {

constexpr uint32_t kF32 = 0, kF16 = 1, kQ8_0 = 8, kBF16 = 30;  // ggml_type of the tower weights this loader accepts

int need_int(const Gguf& g, const std::string& key, uint64_t limit = (1u << 20)) {
    const uint64_t v = g.get_uint(key);
    if (v == 0 || v > limit) throw std::runtime_error("mmproj: implausible value for " + key);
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

ProjectorKind parse_projector(const std::string& name) {
    if (name == "qwen3vl_merger") return ProjectorKind::Qwen3VlMerger;
    if (name == "inkling2v") return ProjectorKind::Inkling2v;
    if (name == "pixtral") return ProjectorKind::Pixtral;
    if (name == "nemotron_omni") return ProjectorKind::NemotronOmni;
    throw std::runtime_error("mmproj: projector type '" + name + "' is not supported");
}

void check_weight_type(const TensorInfo* t, const std::string& name) {
    if (t->type != kF32 && t->type != kF16 && t->type != kQ8_0 && t->type != kBF16)
        throw std::runtime_error("mmproj: tensor " + name + " is not F32, F16, BF16 or Q8_0");
    if (t->type == kQ8_0 && (t->dims.empty() || t->dims[0] % 32 != 0))
        throw std::runtime_error("mmproj: Q8_0 tensor " + name + " has width not divisible by 32");
}

}  // namespace

Mmproj::Mmproj(const std::string& path) : gguf_(std::make_unique<Gguf>(path)) {
    if (gguf_->get_string("general.architecture") != "clip")
        throw std::runtime_error("mmproj: general.architecture is not clip");
    projector_ = gguf_->has("clip.projector_type") ? gguf_->get_string("clip.projector_type")
                                                   : gguf_->get_string("clip.vision.projector_type");
    dims_.kind = parse_projector(projector_);
    read_dims();
    bind();
}

void Mmproj::read_projector_dims() {
    const Gguf& g = *gguf_;
    if (dims_.kind != ProjectorKind::Pixtral) dims_.proj_dim = need_int(g, "clip.vision.projection_dim");
    if (dims_.kind == ProjectorKind::NemotronOmni && g.has("clip.vision.projector.scale_factor"))
        dims_.merge = need_int(g, "clip.vision.projector.scale_factor");
    else if (g.has("clip.vision.spatial_merge_size"))
        dims_.merge = need_int(g, "clip.vision.spatial_merge_size");
    if (dims_.merge != 2) throw std::runtime_error("mmproj: spatial_merge_size must be 2");
    if (dims_.kind == ProjectorKind::Pixtral && g.has("clip.vision.preproc_image_size"))
        dims_.preproc_image_size = need_int(g, "clip.vision.preproc_image_size");
    if (dims_.kind != ProjectorKind::NemotronOmni) return;
    if (g.has("clip.vision.image_min_pixels"))
        dims_.image_min_pixels = need_int(g, "clip.vision.image_min_pixels", 1u << 28);
    if (g.has("clip.vision.image_max_pixels"))
        dims_.image_max_pixels = need_int(g, "clip.vision.image_max_pixels", 1u << 28);
}

void Mmproj::read_dims() {
    const Gguf& g = *gguf_;
    dims_.n_layer = need_int(g, "clip.vision.block_count");
    dims_.n_embd = need_int(g, "clip.vision.embedding_length");
    dims_.n_head = need_int(g, "clip.vision.attention.head_count");
    dims_.n_ff = need_int(g, "clip.vision.feed_forward_length");
    dims_.patch = need_int(g, "clip.vision.patch_size");
    read_projector_dims();
    const bool needs_rope_4 = dims_.kind != ProjectorKind::NemotronOmni;
    if (dims_.n_embd % dims_.n_head != 0 || (needs_rope_4 && dims_.head_dim() % 4 != 0))
        throw std::runtime_error("mmproj: head size does not fit the 2D rotary embedding");
    const bool default_1e5 = dims_.kind == ProjectorKind::Inkling2v || dims_.kind == ProjectorKind::Pixtral;
    dims_.eps = default_1e5 ? 1e-5f : 1e-6f;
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
    check_weight_type(t, name);
    return t;
}

const TensorInfo* Mmproj::optional(const std::string& name, const std::vector<uint64_t>& dims) const {
    const TensorInfo* t = gguf_->find(name);
    if (!t) return nullptr;
    if (t->dims != dims) throw std::runtime_error("mmproj: tensor " + name + " has an unexpected shape");
    check_weight_type(t, name);
    return t;
}

void Mmproj::bind_pos() {
    const uint64_t E = dims_.n_embd;
    pos = gguf_->find("v.position_embd.weight");
    if (!pos || pos->dims.size() != 2 || pos->dims[0] != E || pos->dims[1] == 0)
        throw std::runtime_error("mmproj: v.position_embd.weight is missing or has an unexpected shape");
    check_weight_type(pos, "v.position_embd.weight");
    const auto grid = uint64_t(std::llround(std::sqrt(double(pos->dims[1]))));
    if (grid * grid != pos->dims[1]) throw std::runtime_error("mmproj: the position table is not a square grid");
    dims_.pos_grid = int(grid);
}

void Mmproj::bind_qwen() {
    const uint64_t E = dims_.n_embd, F = dims_.n_ff, P = dims_.patch, M = 4 * E;
    patch0 = need("v.patch_embd.weight", {P, P, 3, E});
    patch1 = need("v.patch_embd.weight.1", {P, P, 3, E});
    patch_b = need("v.patch_embd.bias", {E});
    bind_pos();
    for (int i = 0; i < dims_.n_layer; i++) {
        const std::string b = "v.blk." + std::to_string(i) + ".";
        TowerLayer l;
        l.ln1_w = need(b + "ln1.weight", {E}), l.ln1_b = need(b + "ln1.bias", {E});
        l.qkv_w = need(b + "attn_qkv.weight", {E, 3 * E}), l.qkv_b = need(b + "attn_qkv.bias", {3 * E});
        l.out_w = need(b + "attn_out.weight", {E, E}), l.out_b = need(b + "attn_out.bias", {E});
        l.ln2_w = need(b + "ln2.weight", {E}), l.ln2_b = need(b + "ln2.bias", {E});
        l.up_w = need(b + "ffn_up.weight", {E, F}), l.up_b = need(b + "ffn_up.bias", {F});
        l.down_w = need(b + "ffn_down.weight", {F, E}), l.down_b = need(b + "ffn_down.bias", {E});
        layers_.push_back(l);
    }
    post_ln_w = need("v.post_ln.weight", {E}), post_ln_b = need("v.post_ln.bias", {E});
    mm0_w = need("mm.0.weight", {M, M}), mm0_b = need("mm.0.bias", {M});
    mm2_w = need("mm.2.weight", {M, uint64_t(dims_.proj_dim)}), mm2_b = need("mm.2.bias", {uint64_t(dims_.proj_dim)});
}

void Mmproj::bind_inkling2v() {
    const uint64_t E = dims_.n_embd, F = dims_.n_ff, P = dims_.patch, M = 4 * E;
    patch0 = need("v.patch_embd.weight", {P, P, 3, E});
    bind_pos();
    class_embd = need("v.class_embd", {E});
    class_pos_embd = need("v.class_position_embd.weight", {E});
    dims_.n_registers = 1;
    pre_ln_w = need("v.pre_ln.weight", {E}), pre_ln_b = need("v.pre_ln.bias", {E});
    for (int i = 0; i < dims_.n_layer; i++) {
        const std::string b = "v.blk." + std::to_string(i) + ".";
        TowerLayer l;
        l.ln1_w = need(b + "ln1.weight", {E}), l.ln1_b = need(b + "ln1.bias", {E});
        l.q_w = need(b + "attn_q.weight", {E, E}), l.q_b = need(b + "attn_q.bias", {E});
        l.k_w = need(b + "attn_k.weight", {E, E}), l.k_b = need(b + "attn_k.bias", {E});
        l.v_w = need(b + "attn_v.weight", {E, E}), l.v_b = need(b + "attn_v.bias", {E});
        l.out_w = need(b + "attn_out.weight", {E, E}), l.out_b = need(b + "attn_out.bias", {E});
        l.ls1_w = need(b + "ls1.weight", {E});
        l.ln2_w = need(b + "ln2.weight", {E}), l.ln2_b = need(b + "ln2.bias", {E});
        l.up_w = need(b + "ffn_up.weight", {E, F}), l.up_b = need(b + "ffn_up.bias", {F});
        l.down_w = need(b + "ffn_down.weight", {F, E}), l.down_b = need(b + "ffn_down.bias", {E});
        l.ls2_w = need(b + "ls2.weight", {E});
        layers_.push_back(l);
    }
    mm1_w = need("mm.1.weight", {M, M}), mm1_b = optional("mm.1.bias", {M});
    mm2_w = need("mm.2.weight", {M, uint64_t(dims_.proj_dim)});
    mm2_b = optional("mm.2.bias", {uint64_t(dims_.proj_dim)});
}

void Mmproj::bind_pixtral() {
    const uint64_t E = dims_.n_embd, F = dims_.n_ff, P = dims_.patch, M = 4 * E;
    // Pixtral GGUFs set clip.vision.projection_dim to an internal value (e.g. 16384); mm.2.weight gives the LM width.
    const TensorInfo* mm2 = gguf_->find("mm.2.weight");
    if (!mm2 || mm2->dims.size() != 2 || mm2->dims[0] == 0 || mm2->dims[0] != mm2->dims[1])
        throw std::runtime_error("mmproj: mm.2.weight is missing or has an unexpected shape");
    check_weight_type(mm2, "mm.2.weight");
    dims_.proj_dim = int(mm2->dims[1]);
    const uint64_t D = uint64_t(dims_.proj_dim);
    patch0 = need("v.patch_embd.weight", {P, P, 3, E});
    pre_ln_w = need("v.pre_ln.weight", {E});
    img_break = need("v.token_embd.img_break", {D});
    for (int i = 0; i < dims_.n_layer; i++) {
        const std::string b = "v.blk." + std::to_string(i) + ".";
        TowerLayer l;
        l.ln1_w = need(b + "ln1.weight", {E});
        l.q_w = need(b + "attn_q.weight", {E, E});
        l.k_w = need(b + "attn_k.weight", {E, E});
        l.v_w = need(b + "attn_v.weight", {E, E});
        l.out_w = need(b + "attn_out.weight", {E, E});
        l.ln2_w = need(b + "ln2.weight", {E});
        l.gate_w = need(b + "ffn_gate.weight", {E, F});
        l.up_w = need(b + "ffn_up.weight", {E, F});
        l.down_w = need(b + "ffn_down.weight", {F, E});
        layers_.push_back(l);
    }
    mm_input_norm = need("mm.input_norm.weight", {E});
    mm_patch_merger = need("mm.patch_merger.weight", {M, E});
    mm1_w = need("mm.1.weight", {E, D}), mm1_b = optional("mm.1.bias", {D});
    mm2_w = mm2, mm2_b = optional("mm.2.bias", {D});
}

void Mmproj::bind_nemotron_omni() {
    const uint64_t E = dims_.n_embd, F = dims_.n_ff, P = dims_.patch, M = 4 * E;
    patch0 = need("v.patch_embd.weight", {P, P, 3, E});
    bind_pos();
    class_embd = gguf_->find("v.class_embd");
    if (!class_embd || class_embd->dims.empty() || class_embd->dims[0] != E || class_embd->dims.size() > 2)
        throw std::runtime_error("mmproj: v.class_embd is missing or has an unexpected shape");
    check_weight_type(class_embd, "v.class_embd");
    dims_.n_registers = class_embd->dims.size() == 2 ? int(class_embd->dims[1]) : 1;
    if (dims_.n_registers <= 0) throw std::runtime_error("mmproj: v.class_embd has zero registers");
    for (int i = 0; i < dims_.n_layer; i++) {
        const std::string b = "v.blk." + std::to_string(i) + ".";
        TowerLayer l;
        l.ln1_w = need(b + "ln1.weight", {E}), l.ln1_b = need(b + "ln1.bias", {E});
        l.q_w = need(b + "attn_q.weight", {E, E}), l.q_b = need(b + "attn_q.bias", {E});
        l.k_w = need(b + "attn_k.weight", {E, E}), l.k_b = need(b + "attn_k.bias", {E});
        l.v_w = need(b + "attn_v.weight", {E, E}), l.v_b = need(b + "attn_v.bias", {E});
        l.out_w = need(b + "attn_out.weight", {E, E}), l.out_b = need(b + "attn_out.bias", {E});
        l.ls1_w = optional(b + "ls1.weight", {E});
        l.ln2_w = need(b + "ln2.weight", {E}), l.ln2_b = need(b + "ln2.bias", {E});
        l.up_w = need(b + "ffn_up.weight", {E, F}), l.up_b = need(b + "ffn_up.bias", {F});
        l.down_w = need(b + "ffn_down.weight", {F, E}), l.down_b = need(b + "ffn_down.bias", {E});
        l.ls2_w = optional(b + "ls2.weight", {E});
        layers_.push_back(l);
    }
    mm_mlp0_w = need("mm.model.mlp.0.weight", {M});
    mm_mlp1_w = gguf_->find("mm.model.mlp.1.weight");
    if (!mm_mlp1_w || mm_mlp1_w->dims.size() != 2 || mm_mlp1_w->dims[0] != M || mm_mlp1_w->dims[1] == 0)
        throw std::runtime_error("mmproj: mm.model.mlp.1.weight is missing or has an unexpected shape");
    check_weight_type(mm_mlp1_w, "mm.model.mlp.1.weight");
    mm_mlp3_w = need("mm.model.mlp.3.weight", {mm_mlp1_w->dims[1], uint64_t(dims_.proj_dim)});
}

void Mmproj::bind() {
    switch (dims_.kind) {
        case ProjectorKind::Qwen3VlMerger:
            return bind_qwen();
        case ProjectorKind::Inkling2v:
            return bind_inkling2v();
        case ProjectorKind::Pixtral:
            return bind_pixtral();
        case ProjectorKind::NemotronOmni:
            return bind_nemotron_omni();
    }
}

uint64_t Mmproj::weight_bytes() const {
    uint64_t n = 0;
    for (const TensorInfo& t : gguf_->tensors()) n += t.bytes;
    return n;
}

}  // namespace tona::vision
