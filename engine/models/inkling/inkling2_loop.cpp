// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/inkling/inkling2_loop.h"

#include <algorithm>
#include <format>

#include "models/inkling/kv_format.h"

namespace tona {

uint32_t Inkling2Hparams::layer_of_visit(uint32_t v) const {
    if (loop_count <= 1 || loop_end <= loop_start) return v;
    const uint64_t core = static_cast<uint64_t>(loop_end) - loop_start;
    const uint64_t vv = v;
    const uint64_t core_end = static_cast<uint64_t>(loop_start) + static_cast<uint64_t>(loop_count) * core;
    if (vv < loop_start) return v;
    if (vv < core_end) return static_cast<uint32_t>(loop_start + (vv - loop_start) % core);
    return static_cast<uint32_t>(vv - static_cast<uint64_t>(loop_count - 1) * core);
}

uint32_t Inkling2Hparams::pass_of_visit(uint32_t v) const {
    if (loop_count <= 1 || loop_end <= loop_start) return 0;
    const uint64_t core = static_cast<uint64_t>(loop_end) - loop_start;
    const uint64_t vv = v;
    const uint64_t core_end = static_cast<uint64_t>(loop_start) + static_cast<uint64_t>(loop_count) * core;
    return vv >= loop_start && vv < core_end ? static_cast<uint32_t>((vv - loop_start) / core) : 0;
}

std::vector<Inkling2Visit> Inkling2Hparams::schedule() const {
    const uint64_t core = loop_end > loop_start ? static_cast<uint64_t>(loop_end) - loop_start : 0;
    const uint32_t total = n_visits();
    std::vector<Inkling2Visit> list;
    list.reserve(total);
    for (uint32_t v = 0; v < total; v++) {
        Inkling2Visit x;
        x.index = v;
        x.layer = layer_of_visit(v);
        x.pass = pass_of_visit(v);
        x.in_core = x.layer >= loop_start && x.layer < loop_end;
        x.messages = x.in_core && x.pass > 0;
        x.starts_pass = x.messages && x.layer == loop_start;
        x.slot = x.messages ? static_cast<uint32_t>(static_cast<uint64_t>(n_layer) +
                                                    static_cast<uint64_t>(x.pass - 1) * core + (x.layer - loop_start))
                            : x.layer;
        x.pushes_block = x.layer % res_block == 0;
        list.push_back(x);
    }
    return list;
}

uint32_t Inkling2Hparams::n_global_visits() const {
    uint32_t n = 0;
    for (uint32_t v = 0; v < n_visits(); v++) n += !local[layer_of_visit(v)];
    return n;
}

namespace {

const char* const ARCH_NAME = "inkling2_loop";
std::string prefix() { return std::string(ARCH_NAME) + "."; }

float f32(const Binder& b, const std::string& key) { return (float)b.gguf().get_float(prefix() + key); }

// The layer pattern as the GGUF writes it: an array of bool (llama.cpp) or of integers
std::vector<bool> local_pattern(const Binder& b, uint32_t n_layer) {
    const std::string key = prefix() + "attention.sliding_window_pattern";
    b.check(b.gguf().has(key), "attention.sliding_window_pattern is missing");
    const auto* a = std::get_if<GgufArray>(&b.gguf().kv().at(key).v);
    b.check(a && a->size() == n_layer, std::format("{} does not have {} values", key, n_layer));
    std::vector<bool> out;
    for (const GgufValue& e : *a) {
        if (const auto* x = std::get_if<bool>(&e.v))
            out.push_back(*x);
        else if (const auto* u = std::get_if<uint64_t>(&e.v))
            out.push_back(*u != 0);
        else if (const auto* i = std::get_if<int64_t>(&e.v))
            out.push_back(*i != 0);
        else
            b.fail(key + " holds a value that is no flag");
    }
    return out;
}

// Per-layer arrays must be uniform: the engine's blocks are written for one head count and one expert width
void check_uniform(const Binder& b, const std::string& key, uint32_t n_layer, uint32_t want) {
    const auto v = b.gguf().get_int_array(prefix() + key);
    b.check(v.size() == n_layer, std::format("{} has {} values for {} layers", key, v.size(), n_layer));
    for (int64_t x : v) b.check(x == (int64_t)want, std::format("{} is not {} in every layer", key, want));
}

void read_scalars(const Binder& b, Inkling2Hparams& h) {
    const std::string p = prefix();
    h.n_layer = b.u32(p + "block_count");
    h.d = b.u32(p + "embedding_length");
    h.rms_eps = f32(b, "attention.layer_norm_rms_epsilon");
    h.native_context = b.gguf().has(p + "context_length") ? b.u32(p + "context_length") : 0;
    h.vocab = b.u32(p + "vocab_size");
    h.vocab_real = b.u32(p + "vocab_size_unpadded");
    h.head_dim = b.u32(p + "attention.key_length");
    h.window = b.u32(p + "attention.sliding_window");
    h.conv = b.u32(p + "shortconv.l_cache");
    h.rel = b.u32(p + "attention.relative_length");
    h.rel_extent = b.u32(p + "attention.relative_extent");
    h.qk_clip = f32(b, "attention.qk_clip");
    h.rel_clip = f32(b, "attention.relative_clip");
    h.log_floor = b.u32(p + "attention.log_scale_floor");
    h.log_alpha = f32(b, "attention.log_scale_alpha");
    h.res_block = b.u32(p + "attn_res.block_size");
    h.final_softcap = f32(b, "final_logit_softcapping");
    h.n_expert = b.u32(p + "expert_count");
    h.n_used = b.u32(p + "expert_used_count");
    h.expert_ff = b.u32(p + "expert_feed_forward_length");
    h.expert_scale = f32(b, "expert_weights_scale");
    h.situ_gate = f32(b, "activation.situ_beta");
    h.situ_up = f32(b, "activation.situ_linear_beta");
    h.loop_start = b.u32(p + "loop.start");
    h.loop_end = b.u32(p + "loop.end");
    h.loop_count = b.u32(p + "loop.count");
    h.gate_rank = b.u32(p + "loop.gate_rank");
}

// The attention geometry: one head count for every layer, no RoPE, one key and value length
void check_attention(const Binder& b, Inkling2Hparams& h) {
    const std::string p = prefix();
    h.local = local_pattern(b, h.n_layer);
    const auto heads = b.gguf().get_int_array(p + "attention.head_count");
    h.n_head = heads.empty() ? 0 : (uint32_t)heads[0];
    const auto kv = b.gguf().get_int_array(p + "attention.head_count_kv");
    h.n_head_kv = kv.empty() ? 0 : (uint32_t)kv[0];
    check_uniform(b, "attention.head_count", h.n_layer, h.n_head);
    check_uniform(b, "attention.head_count_kv", h.n_layer, h.n_head_kv);
    b.check(h.n_head > 0 && h.n_head_kv > 0 && h.n_head % h.n_head_kv == 0, "heads are not a multiple of the KV heads");
    b.check(b.u32(p + "attention.value_length") == h.head_dim && b.u32(p + "attention.key_length_swa") == h.head_dim &&
                b.u32(p + "attention.value_length_swa") == h.head_dim,
            "key and value lengths differ");
    b.check(b.u32(p + "rope.dimension_count") == 0, "rope.dimension_count is not 0: the model has no RoPE");
    b.check(h.window > 0 && h.rel_extent == h.window, "the relative bias must span exactly the window");
}

// The loop and the MoE: the core must be whole depth blocks inside the layers and run at least twice
void check_loop_and_moe(const Binder& b, const Inkling2Hparams& h) {
    // Upper bounds on loop fan-out (Inkling-2-Mini uses loop_count = 3 and 48 visits) to prevent uint32_t wraparound
    // and unbounded per-visit state allocation from crafted GGUF metadata.
    constexpr uint32_t kMaxLoopCount = 64;
    constexpr uint64_t kMaxVisits = 1024;
    const std::string p = prefix();
    b.check(h.n_used > 0 && h.n_used <= h.n_expert && h.expert_ff > 0, "expert counts are implausible");
    b.check(h.loop_start > 0 && h.loop_start < h.loop_end && h.loop_end <= h.n_layer && h.loop_count >= 2 &&
                h.gate_rank > 0 && h.loop_start % h.res_block == 0 && h.loop_end % h.res_block == 0,
            "the loop core must be whole blocks inside the layers, run at least twice");
    b.check(h.loop_count <= kMaxLoopCount, "loop.count exceeds the supported maximum");
    const uint64_t core = static_cast<uint64_t>(h.loop_end) - h.loop_start;
    const uint64_t total_visits = static_cast<uint64_t>(h.n_layer) + static_cast<uint64_t>(h.loop_count - 1) * core;
    b.check(total_visits <= kMaxVisits, "total loop visits exceed the supported maximum");
    b.check(!b.gguf().has(p + "loop.varying") || !std::get<bool>(b.gguf().kv().at(p + "loop.varying").v),
            "a variable loop is not supported");
    b.check(!b.gguf().has(p + "expert_shared_count") || b.u32(p + "expert_shared_count") == 0,
            "shared experts are not supported");
}

// Every assumption of the oracle and the kernels that no single key states
void check_assumptions(const Binder& b, Inkling2Hparams& h) {
    check_attention(b, h);
    b.check(h.vocab_real > 0 && h.vocab_real <= h.vocab, "vocab_size_unpadded is outside the padded vocabulary");
    b.check(h.conv >= 2 && h.conv <= 64 && h.rel > 0 && h.res_block > 0 && h.log_floor > 0, "implausible dimensions");
    check_loop_and_moe(b, h);
    for (float x : {h.rms_eps, h.qk_clip, h.rel_clip, h.final_softcap, h.expert_scale, h.situ_gate, h.situ_up})
        b.check(x > 0, "a normalization, clip or scale constant is not positive");
}

// The tensors of the attention of layer l; global layers add three input norms and the dynamic convolution taps
void bind_attention(Binder& b, const Inkling2Hparams& h, const std::string& s, Inkling2Layer& L) {
    const uint64_t d = h.d, q = (uint64_t)h.head_dim * h.n_head, kv = (uint64_t)h.head_dim * h.n_head_kv;
    L.q = b.need(s + "attn_q.weight", {d, q});
    L.k = b.need(s + "attn_k.weight", {d, kv});
    L.v = b.need(s + "attn_v.weight", {d, kv});
    L.o = b.need(s + "attn_output.weight", {q, d});
    L.gate = b.need(s + "attn_gate.weight", {d, q});
    L.q_clip = b.need(s + "attn_q_clip.weight", {h.head_dim, h.n_head});
    L.sink = b.need(s + "attn_sink_proj.weight", {d, h.n_head});
    L.rel = b.need(s + "attn_rel.weight", {d, (uint64_t)h.rel * h.n_head});
    L.rel_bias = b.need(s + "attn_rel_bias.weight", {h.rel, h.rel_extent});
    L.rel_clip = b.need(s + "attn_rel_clip.weight", {h.rel, h.n_head});
    L.k_conv = b.need(s + "attn_k_conv.weight", {h.conv, kv});
    L.v_conv = b.need(s + "attn_v_conv.weight", {h.conv, kv});
    L.post_conv = b.need(s + "attn_post_conv.weight", {h.conv, d});
    L.ffn_post_conv = b.need(s + "ffn_post_conv.weight", {h.conv, d});
    if (L.local) {
        L.attn_norm = b.need(s + "attn_norm.weight", {d});
        return;
    }
    L.q_inp_norm = b.need(s + "attn_q_inp_norm.weight", {d});
    L.k_inp_norm = b.need(s + "attn_k_inp_norm.weight", {d});
    L.v_inp_norm = b.need(s + "attn_v_inp_norm.weight", {d});
    L.k_conv_proj = b.need(s + "attn_k_conv_proj.weight", {d, (uint64_t)h.conv * h.n_head_kv});
    L.v_conv_proj = b.need(s + "attn_v_conv_proj.weight", {d, (uint64_t)h.conv * h.n_head_kv});
}

void bind_experts(Binder& b, const Inkling2Hparams& h, const std::string& s, Inkling2Layer& L) {
    L.ffn_norm = b.need(s + "ffn_norm.weight", {h.d});
    L.moe.router = b.need(s + "ffn_gate_inp.weight", {h.d, h.n_expert});
    L.moe.router_bias = b.need(s + "exp_probs_b.bias", {h.n_expert});
    L.moe.gate_exps = b.need(s + "ffn_gate_up_exps.weight", {h.d, 2ull * h.expert_ff, h.n_expert});
    L.moe.down_exps = b.need(s + "ffn_down_exps.weight", {h.expert_ff, h.d, h.n_expert});
}

void bind_loop(Binder& b, const Inkling2Hparams& h, const std::string& s, Inkling2Loop& C) {
    static const char* const NAMES[4] = {"q", "k", "v", "ffn"};
    const uint64_t d = h.d, r = h.gate_rank;
    C.msg_query = b.need(s + "loop_msg_query.weight", {d, 4});
    for (int i = 0; i < 4; i++) {
        const std::string n = s + "loop_" + NAMES[i] + "_ctrl_";
        C.down[i] = b.need(n + "down.weight", {2 * d, r});
        C.gain[i] = b.need(n + "gain.weight", {r, d});
        C.forget[i] = b.need(n + "forget.weight", {r, d});
    }
}

Inkling2Layer bind_layer(Binder& b, const Inkling2Hparams& h, uint32_t l) {
    const std::string s = std::format("blk.{}.", l);
    Inkling2Layer L;
    L.local = h.is_local(l);
    bind_attention(b, h, s, L);
    // Depth attention queries: layer 0 has none for the attention; a global layer mixes three inputs, a local one
    if (l > 0)
        L.attn_res_query =
            L.local ? b.need(s + "attn_res_query.weight", {h.d}) : b.need(s + "attn_res_query.weight", {h.d, 3});
    L.ffn_res_query = b.need(s + "ffn_res_query.weight", {h.d});
    bind_experts(b, h, s, L);
    if (l >= h.loop_start && l < h.loop_end) bind_loop(b, h, s, L.loop);
    return L;
}

}  // namespace

Inkling2LoopModel::Inkling2LoopModel(Gguf&& file) : ModelBase(ARCH, std::move(file)) {
    const Gguf& g = gguf();
    Binder b(g, ARCH_NAME);
    b.check(detect_arch(g) == ARCH,
            std::format("architecture {} instead of {}", g.get_string("general.architecture"), ARCH_NAME));
    Inkling2Hparams& h = hp_;
    read_scalars(b, h);
    check_assumptions(b, h);

    tok_embd_ = b.need("token_embd.weight", {h.d, h.vocab});
    tok_embd_norm_ = b.need("token_embd_norm.weight", {h.d});
    output_norm_ = b.need("output_norm.weight", {h.d});
    output_res_query_ = b.need("output_res_query.weight", {h.d});
    output_ = b.need("output.weight", {h.d, h.vocab});
    for (uint32_t l = 0; l < h.n_layer; l++) layers_.push_back(bind_layer(b, h, l));
    b.expect_all_used();
    // No RoPE: the positions come from the bias table, so there is no base frequency
    set_dims({h.vocab_real, h.d, h.n_layer, h.native_context, 0.0f, h.rms_eps});
}

WeightPlan Inkling2LoopModel::plan() const {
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
    // One token visits every layer of the visit list: the shared weights are read once per visit, and the controllers
    // of the core only in the passes after the first
    uint64_t dense = output_->bytes, experts = 0;
    for (uint32_t v = 0; v < hp_.n_visits(); v++) {
        const Inkling2Layer& L = layers_[hp_.layer_of_visit(v)];
        const uint64_t per_layer = L.moe.gate_exps->bytes + L.moe.down_exps->bytes;
        experts += per_layer / hp_.n_expert * hp_.n_used;
    }
    for (const auto& t : gguf().tensors()) {
        if (t.name == "token_embd.weight" || t.name == "output.weight" || t.name.contains("_exps.")) continue;
        const auto dot = t.name.find('.', 4);
        const bool in_block = t.name.starts_with("blk.") && dot != std::string::npos;
        if (!in_block) {
            dense += t.bytes;
            continue;
        }
        const uint32_t l = (uint32_t)std::stoul(t.name.substr(4, dot - 4));
        const bool loop = t.name.contains(".loop_");
        for (uint32_t v = 0; v < hp_.n_visits(); v++)
            if (hp_.layer_of_visit(v) == l && (!loop || hp_.pass_of_visit(v) > 0)) dense += t.bytes;
    }
    w.experts_per_token = experts;
    w.dense = dense;
    w.expert_bytes = w.experts / std::max<uint64_t>((uint64_t)hp_.n_layer * hp_.n_expert, 1);
    return w;
}

MoeShape Inkling2LoopModel::moe_shape() const {
    return {hp_.n_layer, hp_.d, hp_.vocab, hp_.n_expert, hp_.n_used, hp_.expert_ff, 0, 0.0f};
}

// Everything that changes the tokens is in the tensors and the keys the constructor checks; the tokenizer and the
// template come with the GGUF
void Inkling2LoopModel::fingerprint(Hasher& h) const {
    h.value(hp_.loop_start);
    h.value(hp_.loop_end);
    h.value(hp_.loop_count);
    // A saved KV state is only valid in the format that wrote it (F16 or int8 rows)
    inkling::hash_kv_format(h, hp_, inkling::kv_format_for(hp_));
}

std::string Inkling2LoopModel::describe() const {
    return std::format(
        "inkling2_loop: {} layers ({} visits, core {}..{} x{}), {} local and {} global, d {}, {} experts (top {}), "
        "vocab {}",
        hp_.n_layer, hp_.n_visits(), hp_.loop_start, hp_.loop_end, hp_.loop_count,
        (uint32_t)std::count(hp_.local.begin(), hp_.local.end(), true),
        (uint32_t)std::count(hp_.local.begin(), hp_.local.end(), false), hp_.d, hp_.n_expert, hp_.n_used,
        hp_.vocab_real);
}

}  // namespace tona
