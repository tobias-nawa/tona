// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/kolibri1/kolibri1.h"

#include <format>
#include <variant>

namespace tona {

namespace {

const char* const ARCH_NAME = "kolibri1";
std::string prefix() { return std::string(ARCH_NAME) + "."; }

void read_scalars(const Binder& b, Kolibri1Hparams& h) {
    const std::string p = prefix();
    const Gguf& g = b.gguf();
    h.n_layer = b.u32(p + "block_count");
    h.d = b.u32(p + "embedding_length");
    h.rms_eps = (float)g.get_float(p + "attention.layer_norm_rms_epsilon");
    h.native_context = g.has(p + "context_length") ? b.u32(p + "context_length") : 0;
    h.n_head = b.u32(p + "attention.head_count");
    h.n_head_kv = b.u32(p + "attention.head_count_kv");
    h.head_dim = b.u32(p + "attention.key_length");
    h.rope_base = (float)g.get_float(p + "rope.freq_base");
    h.window = b.u32(p + "attention.sliding_window");
    h.n_dense = b.u32(p + "leading_dense_block_count");
    h.dense_ff = b.u32(p + "feed_forward_length");
    h.n_expert = b.u32(p + "expert_count");
    h.n_expert_used = b.u32(p + "expert_used_count");
    h.expert_ff = b.u32(p + "expert_feed_forward_length");
    h.shexp_ff = b.u32(p + "expert_shared_feed_forward_length");
    h.index_topk = b.u32(p + "attention.indexer.top_k");
    h.pool_block = b.u32(p + "attention.indexer.candidate_block_size");
    h.pool_blocks = b.u32(p + "attention.indexer.candidate_top_k_blocks");
}

// The per-layer arrays of the GGUF: one value per layer, the layer pattern the kernels are built from
void read_layer_arrays(const Binder& b, Kolibri1Hparams& h) {
    const std::string p = prefix();
    const Gguf& g = b.gguf();
    const auto swa = g.get_bool_array(p + "attention.sliding_window_pattern");
    const auto idx = g.get_bool_array(p + "attention.indexer.types");
    const auto src = g.get_int_array(p + "attention.kv_source_map");
    b.check(swa.size() == h.n_layer && idx.size() == h.n_layer && src.size() == h.n_layer,
            "a per-layer array does not have one value per layer");
    bool pool_seen = false;
    for (uint32_t l = 0; l < h.n_layer; l++) {
        h.is_window.push_back(swa[l]);
        h.is_pool_source.push_back(idx[l]);
        b.check(src[l] >= 0 && src[l] <= (int64_t)l, std::format("layer {}: kv_source_map holds {}", l, src[l]));
        h.kv_source.push_back((uint32_t)src[l]);
        const uint32_t s = h.kv_source[l];
        // A window layer has its own K/V and scores no pool; a sparse layer reads K/V of a sparse layer that owns K/V
        b.check(!swa[l] || (s == l && !idx[l]), std::format("layer {}: a window layer shares K/V or scores a pool", l));
        b.check(swa[l] || !swa[s], std::format("layer {}: reads the K/V of window layer {}", l, s));
        b.check(h.owns_kv(s), std::format("layer {}: reads the K/V of layer {}, which does not own K/V", l, s));
        pool_seen = pool_seen || (!swa[l] && idx[l]);
        b.check(swa[l] || pool_seen, std::format("layer {}: sparse layer without a preceding pool layer", l));
    }
}

// Assumptions of the engine that do not follow from single keys: the routing rule and the shapes the oracle and the
// kernels are written for
void check_assumptions(const Binder& b, const Kolibri1Hparams& h) {
    const std::string p = prefix();
    const Gguf& g = b.gguf();
    b.check(b.u32(p + "expert_gating_func") == 2, "expert_gating_func is not 2 (sigmoid)");
    b.check(!std::get<bool>(g.kv().at(p + "expert_weights_norm").v),
            "expert_weights_norm is true: the model does not renormalize");
    b.check(b.u32(p + "expert_shared_count") == 1, "expert_shared_count is not 1");
    b.check(b.u32(p + "attention.value_length") == h.head_dim, "value_length != key_length");
    b.check(b.u32(p + "rope.dimension_count") == h.head_dim, "RoPE does not rotate the whole head");
    b.check(h.n_head >= 12, "at least 12 Q heads are required for indexer routing");
    b.check(h.n_head_kv > 0 && h.n_head % h.n_head_kv == 0, "Q heads are not a multiple of the KV heads");
    b.check(h.head_dim > 0 && h.head_dim % 16 == 0, "head_dim must be a positive multiple of 16 (NVFP4 blocks)");
    b.check(h.n_expert_used > 0 && h.n_expert_used <= h.n_expert, "expert_used_count is out of range");
    b.check(h.n_dense < h.n_layer && h.window > 0, "dense prefix or window is not set");
    b.check(h.pool_block > 0 && h.pool_blocks > 0 && h.index_topk > 0, "indexer parameters are not set");
    b.check(!g.has(p + "expert_group_count") || b.u32(p + "expert_group_count") == 1,
            "grouped expert selection is not supported");
}

Kolibri1Layer bind_layer(Binder& b, const Kolibri1Hparams& h, uint32_t l) {
    const std::string s = std::format("blk.{}.", l);
    Kolibri1Layer L;
    L.attn_norm = b.need(s + "attn_norm.weight", {h.d});
    L.post_attn_norm = b.need(s + "post_attention_norm.weight", {h.d});
    L.ffn_norm = b.need(s + "ffn_norm.weight", {h.d});
    L.post_ffn_norm = b.need(s + "post_ffw_norm.weight", {h.d});
    const uint64_t hd = h.head_dim, qd = h.n_head * hd;
    L.attn.q = b.need(s + "attn_q.weight", {h.d, qd});
    L.attn.q_norm = b.need(s + "attn_q_norm.weight", {hd});
    L.attn.o = b.need(s + "attn_output.weight", {qd, h.d});
    if (h.owns_kv(l)) {
        L.attn.k = b.need(s + "attn_k.weight", {h.d, h.n_head_kv * hd});
        L.attn.v = b.need(s + "attn_v.weight", {h.d, h.n_head_kv * hd});
        L.attn.k_norm = b.need(s + "attn_k_norm.weight", {hd});
    } else {
        // A layer that reads another layer's K/V must not carry projections of its own
        b.check(!b.gguf().find(s + "attn_k.weight") && !b.gguf().find(s + "attn_v.weight"),
                std::format("layer {} reads the K/V of layer {} but has K/V tensors", l, h.kv_source[l]));
    }
    if (h.is_moe(l)) {
        L.moe = bind_moe_weights(b, s, h.moe());
    } else {
        L.dense_gate = b.need(s + "ffn_gate.weight", {h.d, h.dense_ff});
        L.dense_up = b.need(s + "ffn_up.weight", {h.d, h.dense_ff});
        L.dense_down = b.need(s + "ffn_down.weight", {h.dense_ff, h.d});
    }
    return L;
}

}  // namespace

Kolibri1Model::Kolibri1Model(Gguf&& file) : ModelBase(ARCH, std::move(file)) {
    const Gguf& g = gguf();
    Binder b(g, ARCH_NAME);
    b.check(detect_arch(g) == ARCH,
            std::format("architecture {} instead of {}", g.get_string("general.architecture"), ARCH_NAME));
    Kolibri1Hparams& h = hp_;
    read_scalars(b, h);
    read_layer_arrays(b, h);
    check_assumptions(b, h);

    tok_embd_ = g.find("token_embd.weight");
    b.check(tok_embd_ && tok_embd_->dims.size() == 2 && tok_embd_->dims[0] == h.d,
            "token_embd is missing or has the wrong shape");
    h.vocab = (uint32_t)tok_embd_->dims[1];
    b.check(!g.has(prefix() + "vocab_size") || b.u32(prefix() + "vocab_size") == h.vocab,
            "vocab_size differs from the rows of token_embd");
    b.mark_used("token_embd.weight");
    output_norm_ = b.need("output_norm.weight", {h.d});
    output_ = b.need("output.weight", {h.d, h.vocab});

    for (uint32_t l = 0; l < h.n_layer; l++) layers_.push_back(bind_layer(b, h, l));

    // Nothing may be left over: an unknown tensor means the description is incomplete
    b.expect_all_used();
    set_dims({h.vocab, h.d, h.n_layer, h.native_context, h.rope_base, h.rms_eps});
}

WeightPlan Kolibri1Model::plan() const {
    WeightPlan w;
    for (const auto& t : gguf().tensors()) {
        if (t.name == "token_embd.weight")
            w.embedding += t.bytes;
        else if (t.name.contains("_exps."))
            w.experts += t.bytes;
        else
            w.dense += t.bytes;
    }
    w.dense_lm_head = output_->bytes;
    const uint64_t n_moe = hp_.n_layer - hp_.n_dense;
    w.expert_bytes = w.experts / (n_moe * hp_.n_expert);
    w.experts_per_token = w.expert_bytes * hp_.n_expert_used * n_moe;
    return w;
}

MoeShape Kolibri1Model::moe_shape() const {
    return {hp_.n_layer - hp_.n_dense, hp_.d,         hp_.vocab,    hp_.n_expert,
            hp_.n_expert_used,         hp_.expert_ff, hp_.shexp_ff, hp_.rope_base};
}

// No RoPE scaling: the window layers rotate by position inside 513 cells and the sparse layers have no positions, so
// the tables of a longer context equal the native ones
void Kolibri1Model::fingerprint(Hasher&) const {}

std::string Kolibri1Model::describe() const {
    uint32_t window = 0, owners = 0;
    for (uint32_t l = 0; l < hp_.n_layer; l++) window += hp_.is_window[l], owners += hp_.owns_kv(l);
    return std::format(
        "kolibri1: {} layers ({} window {}, {} indexed, {} own K/V), {} dense + {} MoE with {} experts (top {}), d {}, "
        "vocab {}",
        hp_.n_layer, window, hp_.window, hp_.n_layer - window, owners, hp_.n_dense, hp_.n_layer - hp_.n_dense,
        hp_.n_expert, hp_.n_expert_used, hp_.d, hp_.vocab);
}

}  // namespace tona
