// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/ministral3/ministral3.h"

#include <format>
#include <stdexcept>

namespace tona {

namespace {

uint32_t opt_u32(const Gguf& g, const std::string& key, uint32_t fallback) {
    return g.has(key) ? (uint32_t)g.get_uint(key) : fallback;
}

float opt_f32(const Gguf& g, const std::string& key, float fallback) {
    return g.has(key) ? g.get_float(key) : fallback;
}

Mistral3Hparams read_hparams(const Gguf& g) {
    const std::string arch = g.get_string("general.architecture");
    if (arch != "mistral3") throw std::runtime_error("Mistral3Model: unexpected architecture " + arch);
    Mistral3Hparams h{};
    h.n_layer = (uint32_t)g.get_uint("mistral3.block_count");
    h.d = (uint32_t)g.get_uint("mistral3.embedding_length");
    h.d_ff = (uint32_t)g.get_uint("mistral3.feed_forward_length");
    h.n_head = (uint32_t)g.get_uint("mistral3.attention.head_count");
    h.n_head_kv = (uint32_t)g.get_uint("mistral3.attention.head_count_kv");
    h.head_dim = opt_u32(g, "mistral3.attention.key_length", h.d / h.n_head);
    h.n_rot = opt_u32(g, "mistral3.rope.dimension_count", h.head_dim);
    h.native_context = opt_u32(g, "mistral3.context_length", 16384);
    h.rms_eps = opt_f32(g, "mistral3.attention.layer_norm_rms_epsilon", 1e-5f);
    h.rope_base = opt_f32(g, "mistral3.rope.freq_base", 1e6f);
    h.rope_factor = opt_f32(g, "mistral3.rope.scaling.factor", 1.0f);
    h.yarn_orig_ctx = opt_u32(g, "mistral3.rope.scaling.original_context_length", h.native_context);
    h.yarn_beta_fast = opt_f32(g, "mistral3.rope.scaling.yarn_beta_fast", 32.0f);
    h.yarn_beta_slow = opt_f32(g, "mistral3.rope.scaling.yarn_beta_slow", 1.0f);
    h.attn_temp_scale = opt_f32(g, "mistral3.attention.temperature_scale", 0.0f);
    if (h.n_layer == 0 || h.d == 0 || h.d_ff == 0 || h.n_head == 0 || h.n_head_kv == 0 || h.head_dim == 0)
        throw std::runtime_error("Mistral3Model: zero dimension in hyperparameters");
    if (h.n_head % h.n_head_kv != 0 || h.n_rot == 0 || h.n_rot > h.head_dim || h.n_rot % 2 != 0)
        throw std::runtime_error("Mistral3Model: invalid head or RoPE geometry");
    return h;
}

}  // namespace

Mistral3Model::Mistral3Model(Gguf&& gguf_in) : ModelBase(ArchId::Mistral3, std::move(gguf_in)) {
    const Gguf& g = gguf();
    hp_ = read_hparams(g);
    Binder b(g, "Mistral3");
    tok_embd_ = g.find("token_embd.weight");
    b.check(tok_embd_ && tok_embd_->dims.size() == 2 && tok_embd_->dims[0] == hp_.d,
            "Mistral3: unexpected token_embd.weight shape");
    hp_.vocab = (uint32_t)tok_embd_->dims[1];
    b.mark_used("token_embd.weight");
    output_norm_ = b.need("output_norm.weight", {hp_.d});
    output_ = g.find("output.weight") ? b.need("output.weight", {hp_.d, hp_.vocab}) : tok_embd_;

    const uint64_t qd = (uint64_t)hp_.n_head * hp_.head_dim;
    const uint64_t kvd = (uint64_t)hp_.n_head_kv * hp_.head_dim;
    layers_.resize(hp_.n_layer);
    for (uint32_t l = 0; l < hp_.n_layer; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        Mistral3Layer& L = layers_[l];
        L.attn_norm = b.need(p + "attn_norm.weight", {hp_.d});
        L.attn_q = b.need(p + "attn_q.weight", {hp_.d, qd});
        L.attn_k = b.need(p + "attn_k.weight", {hp_.d, kvd});
        L.attn_v = b.need(p + "attn_v.weight", {hp_.d, kvd});
        L.attn_output = b.need(p + "attn_output.weight", {qd, hp_.d});
        L.ffn_norm = b.need(p + "ffn_norm.weight", {hp_.d});
        L.ffn_gate = b.need(p + "ffn_gate.weight", {hp_.d, hp_.d_ff});
        L.ffn_up = b.need(p + "ffn_up.weight", {hp_.d, hp_.d_ff});
        L.ffn_down = b.need(p + "ffn_down.weight", {hp_.d_ff, hp_.d});
    }
    b.expect_all_used();
    set_dims({hp_.vocab, hp_.d, hp_.n_layer, hp_.native_context, hp_.rope_base, hp_.rms_eps});
}

WeightPlan Mistral3Model::plan() const {
    WeightPlan p{};
    p.embedding = tok_embd_->bytes;
    p.dense_lm_head = output_->bytes;
    p.dense = output_norm_->bytes + (output_ == tok_embd_ ? 0 : output_->bytes);
    for (const Mistral3Layer& L : layers_) {
        p.dense += L.attn_norm->bytes + L.attn_q->bytes + L.attn_k->bytes + L.attn_v->bytes + L.attn_output->bytes +
                   L.ffn_norm->bytes + L.ffn_gate->bytes + L.ffn_up->bytes + L.ffn_down->bytes;
    }
    return p;
}

MoeShape Mistral3Model::moe_shape() const {
    MoeShape s{};
    s.n_layer = 0;
    s.d = hp_.d;
    s.vocab = hp_.vocab;
    s.rope_base = hp_.rope_base;
    return s;
}

const MoeWeights& Mistral3Model::moe_weights(uint32_t) const {
    throw std::logic_error("Mistral3Model: dense architecture has no MoE experts");
}

void Mistral3Model::fingerprint(Hasher& h) const {
    h.value(hp_.n_layer);
    h.value(hp_.d);
    h.value(hp_.d_ff);
    h.value(hp_.n_head);
    h.value(hp_.n_head_kv);
    h.value(hp_.head_dim);
    h.value(hp_.vocab);
    h.value(hp_.yarn_orig_ctx);
    h.value(hp_.rope_base);
    h.value(hp_.rope_factor);
    h.value(hp_.attn_temp_scale);
}

std::string Mistral3Model::describe() const {
    return std::format("mistral3: {} layers, d={}, ff={}, {}Q/{}KV heads (hd={}), vocab={}, ctx={}", hp_.n_layer, hp_.d,
                       hp_.d_ff, hp_.n_head, hp_.n_head_kv, hp_.head_dim, hp_.vocab, hp_.native_context);
}

}  // namespace tona
