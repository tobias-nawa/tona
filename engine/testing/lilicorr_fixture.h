// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Shared synthetic GGUF builders and mock Backend for test_lilicorr.cpp.
#pragma once

#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>
#include <version>

#include "core/backend.h"
#include "testing/test_support.h"

namespace tona::test::lc {

using Dims = std::vector<uint64_t>;
using Spec = std::vector<std::pair<std::string, Dims>>;
using ValMap = std::map<std::string, std::vector<float>>;

// The CUDA test compiles this header as C++20 (nvcc), where std::string::contains does not exist yet.
inline bool has(const std::string& s, const char* part) {
#ifdef __cpp_lib_string_contains
    return s.contains(part);
#else
    return s.find(part) != std::string::npos;
#endif
}

inline constexpr uint64_t D = 8, VOCAB = 16, LATENT = 4, SHEXP = 6;

inline void write_tensors(GgufWriter& w, const Spec& tensors, const ValMap& overrides, uint64_t seed) {
    uint64_t off = 0;
    for (const auto& [n, d] : tensors) {
        uint64_t el = 1;
        for (uint64_t x : d) el *= x;
        w.tensor(n, d, 0, off);
        off += (el * 4 + 31) / 32 * 32;
    }
    w.align();
    for (const auto& [n, d] : tensors) {
        uint64_t el = 1;
        for (uint64_t x : d) el *= x;
        std::vector<float> v(el);
        if (auto it = overrides.find(n); it != overrides.end()) {
            v = it->second;
        } else {
            for (auto& x : v) {
                seed = seed * 6364136223846793005ull + 1442695040888963407ull;
                const float u = (float)((seed >> 40) & 0xFFFF) / 65535.0f - 0.5f;
                x = has(n, "norm.weight") ? 1.0f + 0.1f * u : has(n, ".scale") ? 1.0f + 0.5f * u : 0.4f * u;
            }
        }
        const size_t at = w.b.size();
        w.b.resize(at + (el * 4 + 31) / 32 * 32, 0);
        if (el > 0) std::memcpy(w.b.data() + at, v.data(), el * 4);
    }
}

// special: token ids that get another text and the type user-defined (found by their text inside a prompt)
inline std::string write_tiny_bolt(const TempDir& dir, const std::string& file, const ValMap& ov = {},
                                   const std::vector<std::pair<int, std::string>>& special = {}) {
    Spec s{{"token_embd.weight", {D, VOCAB}},
           {"output_norm.weight", {D}},
           {"output.weight", {D, VOCAB}},
           {"blk.0.attn_norm.weight", {D}},
           {"blk.0.ffn_gate_inp.weight", {D, 4}},
           {"blk.0.exp_probs_b.bias", {4}},
           {"blk.0.ffn_up_exps.weight", {LATENT, 4, 4}},
           {"blk.0.ffn_down_exps.weight", {4, LATENT, 4}},
           {"blk.0.ffn_latent_down.weight", {D, LATENT}},
           {"blk.0.ffn_latent_up.weight", {LATENT, D}},
           {"blk.0.ffn_up_shexp.weight", {D, SHEXP}},
           {"blk.0.ffn_down_shexp.weight", {SHEXP, D}},
           {"blk.1.attn_norm.weight", {D}},
           {"blk.1.attn_q.weight", {D, D}},
           {"blk.1.attn_k.weight", {D, 4}},
           {"blk.1.attn_v.weight", {D, 4}},
           {"blk.1.attn_output.weight", {D, D}}};

    std::vector<std::string> toks;
    toks.reserve(VOCAB);
    std::vector<int32_t> ttypes(VOCAB, 1);
    for (uint64_t i = 0; i < VOCAB; i++) toks.push_back("t" + std::to_string(i));
    toks[11] = "<|im_end|>", ttypes[11] = 3;
    for (const auto& [id, text] : special) toks[(size_t)id] = text, ttypes[(size_t)id] = 4;

    GgufWriter w;
    w.header(s.size(), 34);
    w.kv_str("general.architecture", "nemotron_h_moe");
    w.kv_u32("nemotron_h_moe.block_count", 2);
    w.kv_u32("nemotron_h_moe.context_length", 128);
    w.kv_u32("nemotron_h_moe.embedding_length", D);
    w.kv_arr_i32("nemotron_h_moe.feed_forward_length", {4, 0});
    w.kv_u32("nemotron_h_moe.attention.head_count", 2);
    w.kv_arr_i32("nemotron_h_moe.attention.head_count_kv", {0, 1});
    w.kv_f32("nemotron_h_moe.attention.layer_norm_rms_epsilon", 1e-5f);
    w.kv_u32("nemotron_h_moe.attention.key_length", 4);
    w.kv_u32("nemotron_h_moe.attention.value_length", 4);
    w.kv_u32("nemotron_h_moe.expert_count", 4);
    w.kv_u32("nemotron_h_moe.expert_group_count", 1);
    w.kv_u32("nemotron_h_moe.expert_gating_func", 2);
    w.kv_u32("nemotron_h_moe.vocab_size", VOCAB);
    w.kv_u32("nemotron_h_moe.ssm.conv_kernel", 4);
    w.kv_u32("nemotron_h_moe.ssm.state_size", 2);
    w.kv_u32("nemotron_h_moe.ssm.group_count", 2);
    w.kv_u32("nemotron_h_moe.ssm.inner_size", 8);
    w.kv_u32("nemotron_h_moe.ssm.time_step_rank", 2);
    w.kv_arr_i32("nemotron_h_moe.expert_feed_forward_length", {4, 0});
    w.kv_arr_i32("nemotron_h_moe.expert_used_count", {2, 0});
    w.kv_u32("nemotron_h_moe.expert_shared_feed_forward_length", SHEXP);
    w.kv_u32("nemotron_h_moe.expert_shared_count", 1);
    w.kv_bool("nemotron_h_moe.expert_weights_norm", true);
    w.kv_f32("nemotron_h_moe.expert_weights_scale", 5.0f);
    w.kv_u32("nemotron_h_moe.moe_latent_size", LATENT);
    w.kv_u32("general.quantization_version", 2);
    w.kv_str("tokenizer.ggml.model", "gpt2");
    w.kv_str("tokenizer.ggml.pre", "pixtral");
    w.kv_arr_str("tokenizer.ggml.tokens", toks);
    w.kv_arr_i32("tokenizer.ggml.token_type", ttypes);
    w.kv_arr_str("tokenizer.ggml.merges", {});
    w.kv_u32("tokenizer.ggml.eos_token_id", 11);
    w.kv_u32("tokenizer.ggml.bos_token_id", 1);
    write_tensors(w, s, ov, 1001);
    const std::string path = (dir.path() / file).string();
    w.save(path);
    return path;
}

struct DraftCfg {
    uint32_t d = D, vocab = VOCAB, n_layer = 2, n_head = 2, n_kv = 1, hd = 4, ff = 8, group = 4;
    uint32_t block_size = 8, swa = 16, mask_id = 5;
    std::vector<int32_t> target_layers{0, 1};
    bool lilicorr = true, with_sinks = true, with_scales = true, causal = false;
    uint32_t lc_hidden = 4, lc_topk = 4, lc_heads = 2, lc_layers = 2, lc_factor = 4, lc_mlp = 8;
    float lc_eps = 1e-4f, lc_scale = 8.0f;
    uint32_t sel_rank = 0, sel_topk = 0;
    std::string arch = "dflash", extra_tensor;
};

inline void add_linear(Spec& s, const std::string& p, uint64_t in, uint64_t out, bool scale) {
    s.push_back({p + ".weight", {in, out}});
    s.push_back({p + ".bias", {out}});
    if (scale) s.push_back({p + ".scale", {1}});
}

inline void add_backbone_spec(Spec& s, const DraftCfg& c) {
    const uint64_t P = uint64_t(4) * (c.d / c.group);
    const uint64_t qd = uint64_t(c.n_head) * c.hd;
    const uint64_t kvd = uint64_t(c.n_kv) * c.hd;
    s.push_back({"fc.weight", {c.target_layers.size() * c.d, c.d}});
    if (c.with_scales) s.push_back({"fc.scale", {1}});
    s.push_back({"enc.output_norm.weight", {c.d}});
    s.push_back({"output_norm.weight", {c.d}});
    for (uint32_t l = 0; l < c.n_layer; l++) {
        const std::string p = "blk." + std::to_string(l) + ".";
        s.push_back({p + "attn_norm.weight", {c.d}});
        s.push_back({p + "attn_q.weight", {c.d, qd}});
        s.push_back({p + "attn_k.weight", {c.d, kvd}});
        s.push_back({p + "attn_v.weight", {c.d, kvd}});
        s.push_back({p + "attn_output.weight", {qd, c.d}});
        s.push_back({p + "attn_q_norm.weight", {c.hd}});
        s.push_back({p + "attn_k_norm.weight", {c.hd}});
        if (c.with_sinks) s.push_back({p + "attn_sinks.weight", {c.n_head}});
        s.push_back({p + "attn_conv_base", {c.d, 2, 2}});
        s.push_back({p + "attn_conv_proj.weight", {c.d, P}});
        s.push_back({p + "ffn_norm.weight", {c.d}});
        s.push_back({p + "ffn_conv_base", {c.d, 2, 2}});
        s.push_back({p + "ffn_conv_proj.weight", {c.d, P}});
        s.push_back({p + "ffn_gate.weight", {c.d, c.ff}});
        s.push_back({p + "ffn_up.weight", {c.d, c.ff}});
        s.push_back({p + "ffn_down.weight", {c.ff, c.d}});
        if (c.with_scales) {
            s.push_back({p + "ffn_gate.scale", {1}});
            s.push_back({p + "ffn_up.scale", {1}});
            s.push_back({p + "ffn_down.scale", {1}});
        }
    }
}

inline void add_lilicorr_spec(Spec& s, const DraftCfg& c) {
    const uint64_t S = c.block_size - 1, N = S * c.lc_topk, H = c.lc_hidden;
    if (H != c.d) add_linear(s, "lilicorr.token_proj", c.d, H, c.with_scales);
    add_linear(s, "lilicorr.pass_hidden_proj", c.d, H, c.with_scales);
    add_linear(s, "lilicorr.context_proj", c.d, H, c.with_scales);
    const std::string fp = "blk." + std::to_string(c.n_layer + c.lc_layers) + ".";
    s.push_back({fp + "ffn_norm.weight", {5}});
    s.push_back({fp + "ffn_norm.bias", {5}});
    add_linear(s, fp + "ffn_up", 5, H, false);
    add_linear(s, fp + "ffn_down", H, H, false);
    s.push_back({"lilicorr.slot_embedding.weight", {H, S}});
    s.push_back({"lilicorr.rank_embedding.weight", {H, c.lc_topk}});
    s.push_back({"lilicorr.attention_bias.bias", {N, N, c.lc_heads}});
    for (uint32_t i = 0; i < c.lc_layers; i++) {
        const std::string bp = "blk." + std::to_string(c.n_layer + i) + ".";
        s.push_back({bp + "attn_norm.weight", {H}});
        s.push_back({bp + "ffn_norm.weight", {H}});
        add_linear(s, "lilicorr.layers." + std::to_string(i) + ".attn.in_proj", H, 3 * H, false);
        add_linear(s, bp + "attn_output", H, H, c.with_scales);
        add_linear(s, bp + "ffn_up", H, c.lc_mlp, c.with_scales);
        add_linear(s, bp + "ffn_down", c.lc_mlp, H, c.with_scales);
    }
    s.push_back({"lilicorr.output_norm.weight", {H}});
    s.push_back({"lilicorr.anchor_norm.weight", {H}});
    add_linear(s, "lilicorr.factor_input_proj", 3 * H, H, false);
    add_linear(s, "lilicorr.out_head", H, c.lc_factor, false);
    add_linear(s, "lilicorr.in_head", H, c.lc_factor, false);
    add_linear(s, "lilicorr.anchor_out_head", H, c.lc_factor, false);
}

inline Spec draft_spec(const DraftCfg& c) {
    Spec s;
    add_backbone_spec(s, c);
    if (c.lilicorr) {
        add_lilicorr_spec(s, c);
    } else if (c.sel_rank > 0 && c.sel_topk > 0) {
        s.push_back({"selector_hidden.weight", {c.d, c.sel_rank}});
        s.push_back({"selector_predecessor.weight", {c.sel_rank, c.vocab}});
        s.push_back({"selector_successor.weight", {c.sel_rank, c.vocab}});
    }
    if (!c.extra_tensor.empty()) s.push_back({c.extra_tensor, {4}});
    return s;
}

inline std::string write_draft(const TempDir& dir, const std::string& file, const DraftCfg& c, const ValMap& ov = {}) {
    const Spec s = draft_spec(c);
    GgufWriter w;
    w.header(s.size(), 18 + (c.lilicorr ? 8 : 0));
    w.kv_str("general.architecture", c.arch);
    w.kv_u32("dflash.block_count", c.n_layer);
    w.kv_u32("dflash.embedding_length", c.d);
    w.kv_u32("dflash.feed_forward_length", c.ff);
    w.kv_u32("dflash.attention.head_count", c.n_head);
    w.kv_u32("dflash.attention.head_count_kv", c.n_kv);
    w.kv_u32("dflash.attention.key_length", c.hd);
    w.kv_u32("dflash.attention.sliding_window", c.swa);
    w.kv_u32("dflash.block_size", c.block_size);
    w.kv_u32("dflash.conv_kernel_size", 2);
    w.kv_u32("dflash.conv_group_size", c.group);
    w.kv_u32("dflash.selector_rank", c.sel_rank);
    w.kv_u32("dflash.selector_top_k", c.sel_topk);
    w.kv_f32("dflash.attention.layer_norm_rms_epsilon", 1e-6f);
    w.kv_f32("dflash.rope.freq_base", 10000.0f);
    w.kv_u32("tokenizer.ggml.mask_token_id", c.mask_id);
    w.kv_arr_i32("dflash.target_layers", c.target_layers);
    w.kv_bool("dflash.attention.causal", c.causal);
    if (c.lilicorr) {
        w.kv_u32("lilicorr.hidden_size", c.lc_hidden);
        w.kv_u32("lilicorr.candidate_topk", c.lc_topk);
        w.kv_u32("lilicorr.num_heads", c.lc_heads);
        w.kv_u32("lilicorr.num_layers", c.lc_layers);
        w.kv_u32("lilicorr.factor_dim", c.lc_factor);
        w.kv_u32("lilicorr.mlp_hidden_size", c.lc_mlp);
        w.kv_f32("lilicorr.vector_eps", c.lc_eps);
        w.kv_f32("lilicorr.logit_scale", c.lc_scale);
    }
    write_tensors(w, s, ov, 2026);
    const std::string path = (dir.path() / file).string();
    w.save(path);
    return path;
}

class MockBackend final : public tona::backend::Backend {
public:
    MockBackend(uint32_t vocab, uint32_t d, uint32_t gate_rank)
        : vocab_(vocab), d_(d), gate_rank_(gate_rank), anchor_(d, 0.1f) {}

    std::vector<int> draft_nbs;
    tona::backend::Info info() const override { return {"mock"}; }
    const tona::backend::Stats& stats() const override { return stats_; }
    const float* forward(const int32_t* tok, int nb) override {
        last_tok_.assign(tok, tok + nb);
        logits_.assign((size_t)nb * vocab_, -5.0f);
        // Reject drafts by picking tokens in [0..5] while drafts pick 7, so Generator sets s.full = false
        for (int i = 0; i < nb; i++) logits_[(size_t)i * vocab_ + (size_t)((pos_ + i + 2) % 6)] = 5.0f;
        return logits_.data();
    }
    const float* forward_multi(const int*, const int*, int, const int32_t*) override { return logits_.data(); }
    void commit(int m) override {
        for (int i = 0; i < m; i++) tokens_.push_back(last_tok_[(size_t)i]);
        pos_ += m;
    }
    void prefill(const int32_t* tok, int n, std::vector<float>*) override {
        tokens_.insert(tokens_.end(), tok, tok + n), pos_ += n;
    }
    int prefill_chunk() const override { return 0; }
    void reset() override { pos_ = 0, tokens_.clear(); }
    void recover() override { reset(); }
    int64_t pos() const override { return pos_; }
    int64_t max_ctx() const override { return 128; }
    const std::vector<int32_t>& tokens() const override { return tokens_; }
    void save_state() override {}
    void load_state() override {}
    bool has_state() const override { return false; }
    const std::vector<int32_t>& snap_tokens() const override { return empty_; }
    const std::vector<int32_t>& snap_tokens_of(int) const override { return empty_; }
    void stash(tona::backend::HostSnap&) const override {}
    size_t stash_bytes() const override { return 0; }
    void unstash(const tona::backend::HostSnap&) override {}
    bool snap_fits(const tona::backend::HostSnap&) const override { return false; }
    size_t state_bytes() const override { return 0; }
    size_t dring_bytes() const override { return 0; }
    size_t kv_row_bytes() const override { return 0; }
    int seqs() const override { return 1; }
    int slot() const override { return 0; }
    void use_slot(int) override {}
    void draft(int, const float*, int nb) override {
        if (nb <= 1) return;
        draft_nbs.push_back(nb);
        dlog_.assign((size_t)(nb - 1) * vocab_, -2.0f);
        for (int i = 0; i < nb - 1; i++) dlog_[(size_t)i * vocab_ + 7] = 6.0f;
        dgate_.assign((size_t)(nb - 1) * gate_rank_, 0.1f);
        dhid_.assign((size_t)(nb - 1) * d_, 0.2f);
    }
    const float* draft_logits() const override { return (gpu_lc_on && !gpu_lc_expose_bufs) ? nullptr : dlog_.data(); }
    const float* draft_gate() const override { return dgate_.data(); }
    const float* draft_hidden() const override { return (gpu_lc_on && !gpu_lc_expose_bufs) ? nullptr : dhid_.data(); }
    const float* draft_anchor() const override { return (gpu_lc_on && !gpu_lc_expose_bufs) ? nullptr : anchor_.data(); }
    bool draft_lilicorr_result(std::vector<int32_t>& tokens, std::vector<float>& probs) const override {
        if (!gpu_lc_on) return false;
        tokens = gpu_lc_tokens;
        probs = gpu_lc_probs;
        return true;
    }
    const tona::backend::PassCosts* pass_costs() const override { return custom_costs ? &costs : nullptr; }
    bool gpu_lc_on = false;
    bool gpu_lc_expose_bufs = false;
    std::vector<int32_t> gpu_lc_tokens;
    std::vector<float> gpu_lc_probs;
    bool custom_costs = false;
    tona::backend::PassCosts costs{};
    bool has_mtp() const override { return false; }
    tona::backend::MtpPick mtp_fill(int32_t) override { return {}; }
    tona::backend::MtpPick mtp_step(int32_t) override { return {}; }
    void mtp_step_multi(const int*, const int32_t*, int, tona::backend::MtpPick*) override {}
    void mtp_keep_logits(bool) override {}
    const float* mtp_logits() const override { return nullptr; }
    size_t mtp_rows() const override { return 0; }
    int32_t mtp_token(size_t) const override { return -1; }

private:
    uint32_t vocab_, d_, gate_rank_;
    int64_t pos_ = 0;
    tona::backend::Stats stats_;
    std::vector<int32_t> tokens_, last_tok_, empty_;
    std::vector<float> logits_, dlog_, dgate_, dhid_, anchor_;
};

}  // namespace tona::test::lc
