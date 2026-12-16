// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/qwen3_embed/model.h"

#include <format>
#include <limits>

namespace tona::qwen3_embed {

namespace {

constexpr const char* kArch = "qwen3-embedding";

Dims read_dims(const Binder& b, const Gguf& g) {
    Dims h;
    h.d = b.u32("qwen3.embedding_length");
    h.n_layer = b.u32("qwen3.block_count");
    h.n_head = b.u32("qwen3.attention.head_count");
    h.n_head_kv = b.u32("qwen3.attention.head_count_kv");
    h.head_dim = b.u32("qwen3.attention.key_length");
    h.ff = b.u32("qwen3.feed_forward_length");
    h.context = b.u32("qwen3.context_length");
    h.rope_base = (float)g.get_float("qwen3.rope.freq_base");
    h.eps = (float)g.get_float("qwen3.attention.layer_norm_rms_epsilon");
    b.check(g.get_uint("qwen3.attention.value_length") == h.head_dim, "value_length differs from key_length");
    b.check(h.n_layer > 0 && h.d > 0 && h.ff > 0 && h.n_head > 0 && h.head_dim > 0,
            "model dimensions must be positive");
    b.check(h.n_head_kv > 0 && h.n_head % h.n_head_kv == 0, "head_count is not a multiple of head_count_kv");
    b.check(h.head_dim % 2 == 0 && h.head_dim <= 256, "head_dim must be even and at most 256");
    const uint64_t q_dim = static_cast<uint64_t>(h.n_head) * h.head_dim;
    b.check(q_dim <= std::numeric_limits<uint32_t>::max(), "attention query dimension exceeds uint32");
    b.check(h.d % 32 == 0 && h.ff % 32 == 0 && q_dim % 32 == 0, "widths must be multiples of 32 (Q8_0 blocks)");
    b.check(!g.has("qwen3.rope.scaling.type"), "RoPE scaling is not supported");
    b.check(g.has("tokenizer.ggml.add_eos_token") && std::get<bool>(g.kv().at("tokenizer.ggml.add_eos_token").v),
            "the pooled token is the EOS the tokenizer appends; add_eos_token is not set");
    h.eos = (int32_t)g.get_uint("tokenizer.ggml.eos_token_id");
    return h;
}

void check_type(const Binder& b, T t, uint32_t want) {
    b.check(t->type == want, std::format("{} has ggml type {}, expected {}", t->name, t->type, want));
}

}  // namespace

bool is_qwen3_embedding(const Gguf& g) {
    return g.has("general.architecture") && g.get_string("general.architecture") == "qwen3" &&
           g.has("qwen3.pooling_type") && g.get_uint("qwen3.pooling_type") == kPoolingLast;
}

Model::Model(const std::string& path) : gguf_(path), tok_(gguf_) {
    const Gguf& g = gguf_;
    Binder b(g, kArch);
    b.check(is_qwen3_embedding(g), "not a qwen3 model with last-token pooling");
    dims_ = read_dims(b, g);
    Dims& h = dims_;
    tok_embd_ = g.find("token_embd.weight");
    b.check(tok_embd_ && tok_embd_->dims.size() == 2 && tok_embd_->dims[0] == h.d,
            "token_embd is missing or has the wrong shape");
    h.vocab = (uint32_t)tok_embd_->dims[1];
    b.check(h.eos >= 0 && (uint32_t)h.eos < h.vocab, "eos_token_id is outside the vocabulary");
    b.mark_used("token_embd.weight");
    check_type(b, tok_embd_, kGgmlQ8_0);
    out_norm_ = b.need("output_norm.weight", {h.d});
    check_type(b, out_norm_, kGgmlF32);
    AttentionDims ad{h.d, h.n_head, h.n_head_kv, h.head_dim};
    ad.qk_norm = true;
    for (uint32_t l = 0; l < h.n_layer; l++) {
        const std::string s = std::format("blk.{}.", l);
        Layer L;
        L.attn_norm = b.need(s + "attn_norm.weight", {h.d});
        L.ffn_norm = b.need(s + "ffn_norm.weight", {h.d});
        L.attn = bind_attention_weights(b, s, ad);
        L.gate = b.need(s + "ffn_gate.weight", {h.d, h.ff});
        L.up = b.need(s + "ffn_up.weight", {h.d, h.ff});
        L.down = b.need(s + "ffn_down.weight", {h.ff, h.d});
        for (T t : {L.attn_norm, L.ffn_norm, L.attn.q_norm, L.attn.k_norm}) check_type(b, t, kGgmlF32);
        for (T t : {L.attn.q, L.attn.k, L.attn.v, L.attn.o, L.gate, L.up, L.down}) check_type(b, t, kGgmlQ8_0);
        layers_.push_back(L);
    }
    // The input embedding is tied to the output; a file with its own output.weight is another model
    b.expect_all_used();
}

std::vector<int32_t> Model::encode(const std::string& text) const {
    // Decision: special-token text in a document stays literal text (llama.cpp parses it as the control token). Text of
    // files must never become control tokens of the model; 52 of 4,537 index chunks differ from llama.cpp for this
    // reason (research/measurements/2026-11-29-qwen3-embedding.md).
    std::vector<int32_t> ids = tok_.encode(text, Tokenizer::Special::none);
    ids.push_back(dims_.eos);
    return ids;
}

std::string Model::name() const {
    return gguf_.has("general.name") ? gguf_.get_string("general.name") : std::string("qwen3-embedding");
}

}  // namespace tona::qwen3_embed
