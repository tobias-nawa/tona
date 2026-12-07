// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/granite_docling/granite_docling.h"

#include <format>
#include <stdexcept>

namespace tona {

GraniteDoclingModel::GraniteDoclingModel(Gguf&& gguf_in) : ModelBase(ArchId::GraniteDocling, std::move(gguf_in)) {
    const Gguf& g = gguf();
    hp_ = read_granite_docling_hparams(g);
    Binder b(g, "GraniteDocling");
    tok_embd_ = g.find("token_embd.weight");
    b.check(tok_embd_ && tok_embd_->dims.size() == 2 && tok_embd_->dims[0] == hp_.d,
            "GraniteDocling: unexpected token_embd.weight shape");
    hp_.vocab = static_cast<uint32_t>(tok_embd_->dims[1]);
    b.mark_used("token_embd.weight");
    output_norm_ = b.need("output_norm.weight", {hp_.d});
    // Both 500M and 2B checkpoints tie lm_head.weight to token_embd.weight (tie_word_embeddings: true).
    output_ = g.find("output.weight") ? b.need("output.weight", {hp_.d, hp_.vocab}) : tok_embd_;

    const uint64_t qd = static_cast<uint64_t>(hp_.n_head) * hp_.head_dim;
    const uint64_t kvd = static_cast<uint64_t>(hp_.n_head_kv) * hp_.head_dim;
    layers_.resize(hp_.n_layer);
    for (uint32_t l = 0; l < hp_.n_layer; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        GraniteDoclingLayer& L = layers_[l];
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
    if (hp_.has_vision && g.find("v.patch_embd.weight") != nullptr) {
        vision_ = bind_vision_weights(b, hp_.vision);
        has_vision_weights_ = true;
    }
    b.expect_all_used();
    set_dims({hp_.vocab, hp_.d, hp_.n_layer, hp_.native_context, hp_.rope_base, hp_.rms_eps});
}

WeightPlan GraniteDoclingModel::plan() const {
    WeightPlan p{};
    p.embedding = tok_embd_->bytes;
    p.dense_lm_head = output_->bytes;
    p.dense = output_norm_->bytes + (output_ == tok_embd_ ? 0 : output_->bytes);
    for (const GraniteDoclingLayer& L : layers_) {
        p.dense += L.attn_norm->bytes + L.attn_q->bytes + L.attn_k->bytes + L.attn_v->bytes + L.attn_output->bytes +
                   L.ffn_norm->bytes + L.ffn_gate->bytes + L.ffn_up->bytes + L.ffn_down->bytes;
    }
    return p;
}

MoeShape GraniteDoclingModel::moe_shape() const {
    MoeShape s{};
    s.n_layer = 0;
    s.d = hp_.d;
    s.vocab = hp_.vocab;
    s.rope_base = hp_.rope_base;
    return s;
}

const MoeWeights& GraniteDoclingModel::moe_weights(uint32_t) const {
    throw std::logic_error("GraniteDoclingModel: dense architecture has no MoE experts");
}

void GraniteDoclingModel::fingerprint(Hasher& h) const {
    h.value(hp_.n_layer);
    h.value(hp_.d);
    h.value(hp_.d_ff);
    h.value(hp_.n_head);
    h.value(hp_.n_head_kv);
    h.value(hp_.head_dim);
    h.value(hp_.vocab);
    h.value(hp_.rope_base);
    h.value(hp_.embedding_multiplier);
    h.value(hp_.residual_multiplier);
    h.value(hp_.attention_multiplier);
    h.value(hp_.logits_scaling);
    h.value(hp_.image_token_id);
    if (hp_.has_vision) {
        h.value(hp_.vision.n_layer);
        h.value(hp_.vision.d);
        h.value(hp_.vision.scale_factor);
        for (uint32_t idx : hp_.vision.deepstack_indexes) h.value(idx);
    }
}

std::string GraniteDoclingModel::describe() const {
    std::string out =
        std::format("granite_docling: {} layers, d={}, ff={}, {}Q/{}KV heads (hd={}), vocab={}, ctx={}", hp_.n_layer,
                    hp_.d, hp_.d_ff, hp_.n_head, hp_.n_head_kv, hp_.head_dim, hp_.vocab, hp_.native_context);
    if (hp_.has_vision) {
        out += std::format(", siglip2 {}L d={} p={} sf={}", hp_.vision.n_layer, hp_.vision.d, hp_.vision.patch_size,
                           hp_.vision.scale_factor);
    }
    return out;
}

}  // namespace tona
