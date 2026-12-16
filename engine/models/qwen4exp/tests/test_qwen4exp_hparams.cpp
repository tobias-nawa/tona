// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The hyperparameters of qwen4exp from the metadata alone (no tensors): the M-RoPE sections and the image token id of
// the PLE hash reach the Hparams and the MoeShape, and a file without sections leaves them 0.
#include <exception>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "models/model_registry.h"
#include "models/qwen4exp/qwen4exp.h"
#include "models/ref/ref.h"
#include "testing/test_support.h"

using tona::test::GgufWriter;

namespace {

struct HparamCfg {
    bool sections = false;
    uint64_t n_tensors = 0;
    uint32_t n_layer = 4;
    uint32_t d = 8;
    const char* pre = nullptr;
    uint32_t full_attn_interval = 2;
    uint32_t dn_k_heads = 2;
    uint32_t dn_v_heads = 4;
    uint32_t dn_head_dim = 4;
    uint32_t dn_conv = 4;
    std::optional<uint32_t> ssm_inner;
    uint32_t n_head_kv = 2;
    uint32_t head_dim = 4;
    uint32_t rope_dims = 4;
    std::optional<uint32_t> ple_dim;
    uint32_t ple_ngram = 3;
    uint32_t ple_heads_per_ngram = 2;
    uint32_t ple_conv = 4;
    uint32_t n_expert = 4;
    uint32_t n_expert_used = 2;
    std::vector<int32_t> compress_ratios;
    std::vector<int32_t> ple_layers = {0};
    std::vector<int32_t> ple_mult = {1, 2, 3};
    std::vector<int32_t> ple_vocab = {10, 10, 10, 10};
    std::vector<int32_t> ple_offsets = {0, 10, 20, 30};
};

// 4 layers, every 2nd one QSA (indexer block 4); d 8 = 4 PLE heads of 2
void write_keys(GgufWriter& w, const HparamCfg& c) {
    const std::string p = "qwen4exp.";
    const uint32_t ssm_inner = c.ssm_inner ? *c.ssm_inner : c.dn_v_heads * c.dn_head_dim;
    const uint32_t ple_dim = c.ple_dim ? *c.ple_dim : c.d / 4;
    w.header(c.n_tensors, 36 + (c.sections ? 1u : 0u) + (c.pre ? 1u : 0u));
    w.kv_str("general.architecture", "qwen4exp");
    if (c.pre) w.kv_str("tokenizer.ggml.pre", c.pre);
    for (const auto& [k, v] :
         std::vector<std::pair<std::string, uint32_t>>{{"block_count", c.n_layer},
                                                       {"embedding_length", c.d},
                                                       {"hyper_connection.count", 2},
                                                       {"hyper_connection.low_rank", 2},
                                                       {"full_attention_interval", c.full_attn_interval},
                                                       {"ssm.group_count", c.dn_k_heads},
                                                       {"ssm.time_step_rank", c.dn_v_heads},
                                                       {"ssm.state_size", c.dn_head_dim},
                                                       {"ssm.conv_kernel", c.dn_conv},
                                                       {"ssm.inner_size", ssm_inner},
                                                       {"attention.head_count", 4},
                                                       {"attention.head_count_kv", c.n_head_kv},
                                                       {"attention.key_length", c.head_dim},
                                                       {"attention.value_length", c.head_dim},
                                                       {"rope.dimension_count", c.rope_dims},
                                                       {"attention.indexer.head_count", 4},
                                                       {"attention.indexer.key_length", 128},
                                                       {"attention.indexer.top_k", 8},
                                                       {"expert_count", c.n_expert},
                                                       {"expert_used_count", c.n_expert_used},
                                                       {"expert_feed_forward_length", 4},
                                                       {"expert_shared_feed_forward_length", 4},
                                                       {"embedding_length_per_layer_input", ple_dim},
                                                       {"ple.ngram_size", c.ple_ngram},
                                                       {"ple.heads_per_ngram", c.ple_heads_per_ngram},
                                                       {"ple.conv_kernel", c.ple_conv},
                                                       {"ple.eos_token_id", 1},
                                                       {"ple.image_token_id", 7}})
        w.kv_u32(p + k, v);
    w.kv_f32(p + "attention.layer_norm_rms_epsilon", 1e-6f);
    w.kv_f32(p + "rope.freq_base", 10000.0f);
    std::vector<int32_t> ratios = c.compress_ratios;
    if (ratios.empty()) {
        ratios.assign(c.n_layer, 0);
        for (uint32_t l = 1; l < c.n_layer; l += 2) ratios[l] = 4;
    }
    w.kv_arr_i32(p + "attention.compress_ratios", ratios);
    w.kv_arr_i32(p + "ple.layers", c.ple_layers);
    w.kv_arr_i32(p + "ple.layer_multipliers", c.ple_mult);
    w.kv_arr_i32(p + "ple.head_vocab_sizes", c.ple_vocab);
    w.kv_arr_i32(p + "ple.head_offsets", c.ple_offsets);
    if (c.sections) w.kv_arr_i32(p + "rope.dimension_sections", {11, 11, 10, 0, 99});
}

void write_keys(GgufWriter& w, bool sections, uint64_t n_tensors = 0, uint32_t n_layer = 4, const char* pre = nullptr) {
    HparamCfg c;
    c.sections = sections, c.n_tensors = n_tensors, c.n_layer = n_layer, c.pre = pre;
    write_keys(w, c);
}

struct TensorEntry {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type = 0;  // F32 by default
};

struct FusedCfg {
    uint32_t d = 8;
    uint32_t nv = 4;
    uint32_t beta_alpha_type = 0;
    const char* pre = nullptr;
};

void add_layer_tensors(std::vector<TensorEntry>& ts, uint32_t l, const FusedCfg& cfg) {
    const uint64_t d = cfg.d, hc = 2 * d, nv = cfg.nv, vd = nv * 4;
    const std::string s = "blk." + std::to_string(l) + ".";
    for (const char* kind : {"attn", "ffn"}) {
        ts.push_back({s + "hc_" + kind + "_norm.weight", {hc}});
        ts.push_back({s + "hc_" + kind + "_down_inject.weight", {hc, 4}});
        ts.push_back({s + "hc_" + kind + "_up.weight", {2, hc}});
    }
    if (l % 2 == 0) {
        ts.push_back({s + "attn_qkv_gate.weight", {d, 16 + 2 * vd}});
        ts.push_back({s + "ssm_beta_alpha.weight", {d, 2 * nv}, cfg.beta_alpha_type});
        ts.push_back({s + "ssm_conv1d.weight", {4, 16 + vd}});
        ts.push_back({s + "ssm_dt.bias", {nv}});
        ts.push_back({s + "ssm_a", {nv}});
        ts.push_back({s + "ssm_norm.weight", {4}});
        ts.push_back({s + "ssm_out.weight", {vd, d}});
    } else {
        ts.push_back({s + "attn_q.weight", {d, 32}});
        ts.push_back({s + "attn_k.weight", {d, 8}});
        ts.push_back({s + "attn_v.weight", {d, 8}});
        ts.push_back({s + "attn_output.weight", {16, d}});
        ts.push_back({s + "attn_q_norm.weight", {4}});
        ts.push_back({s + "attn_k_norm.weight", {4}});
        ts.push_back({s + "indexer.q_proj.weight", {d, 512}});
        ts.push_back({s + "indexer.k_proj.weight", {d, 128}});
        ts.push_back({s + "indexer.q_norm.weight", {128}});
        ts.push_back({s + "indexer.k_norm.weight", {128}});
    }
    ts.push_back({s + "ffn_gate_inp.weight", {d, 4}});
    ts.push_back({s + "ffn_gate_exps.weight", {d, 4, 4}});
    ts.push_back({s + "ffn_up_exps.weight", {d, 4, 4}});
    ts.push_back({s + "ffn_down_exps.weight", {4, d, 4}});
    ts.push_back({s + "ffn_gate_inp_shexp.weight", {d}});
    ts.push_back({s + "ffn_gate_shexp.weight", {d, 4}});
    ts.push_back({s + "ffn_up_shexp.weight", {d, 4}});
    ts.push_back({s + "ffn_down_shexp.weight", {4, d}});
    if (l == 0) {
        ts.push_back({s + "ple_key.weight", {d, hc}});
        ts.push_back({s + "ple_value.weight", {d, d}});
        ts.push_back({s + "ple_conv1d.weight", {4, hc}});
        ts.push_back({s + "ple_norm_key.weight", {hc}});
        ts.push_back({s + "ple_norm_query.weight", {hc}});
        ts.push_back({s + "ple_norm_conv.weight", {hc}});
    }
}

std::string write_fused_gguf(const tona::test::TempDir& dir, const std::string& name, const FusedCfg& cfg) {
    const uint64_t d = cfg.d, hc = 2 * d;
    std::vector<TensorEntry> ts = {{"token_embd.weight", {d, 16}},   {"output.weight", {d, 16}},
                                   {"output_hc_norm.weight", {hc}},  {"output_hc_down.weight", {hc, 2}},
                                   {"output_hc_up.weight", {2, hc}}, {"per_layer_token_embd.weight", {d / 4, 40}}};
    add_layer_tensors(ts, 0, cfg);
    add_layer_tensors(ts, 1, cfg);
    HparamCfg hc_cfg;
    hc_cfg.sections = true, hc_cfg.n_tensors = ts.size(), hc_cfg.n_layer = 2;
    hc_cfg.d = cfg.d, hc_cfg.dn_v_heads = cfg.nv, hc_cfg.pre = cfg.pre;
    GgufWriter w;
    write_keys(w, hc_cfg);
    uint64_t off = 0;
    for (const auto& t : ts) {
        const tona::GgmlTypeInfo* ti = tona::ggml_type_info(t.type);
        w.tensor(t.name, t.dims, t.type, off);
        uint64_t elems = 1;
        for (uint64_t dim : t.dims) elems *= dim;
        const uint64_t bytes = elems / ti->block_elems * ti->block_bytes;
        off = (off + bytes + 31) / 32 * 32;
    }
    w.align();
    w.b.resize(w.b.size() + (size_t)off, 0);
    const auto path = dir.path() / name;
    w.save(path);
    return path.string();
}

void test_fused_tensors(const tona::test::TempDir& dir) {
    const std::string path = write_fused_gguf(dir, "fused.gguf", {});
    const tona::Qwen4ExpModel m(path);
    EXPECT(m.chat_family() == tona::ChatFamily::Qwen3Coder);
    const tona::Layer& dn = m.layers()[0];
    EXPECT(dn.gr_attn.down->dims == (std::vector<uint64_t>{16, 2}) &&
           dn.gr_attn.inject->dims == (std::vector<uint64_t>{16, 2}));
    EXPECT(dn.gr_attn.inject->data == dn.gr_attn.down->data + dn.gr_attn.down->bytes);
    EXPECT(dn.qkv->dims == (std::vector<uint64_t>{8, 32}) && dn.gate->dims == (std::vector<uint64_t>{8, 16}));
    EXPECT(dn.gate->data == dn.qkv->data + dn.qkv->bytes);
    EXPECT(dn.beta->dims == (std::vector<uint64_t>{8, 4}) && dn.alpha->dims == (std::vector<uint64_t>{8, 4}));
    EXPECT(dn.alpha->data == dn.beta->data + dn.beta->bytes);
    const auto oracle = tona::ref::make_oracle(m);
    EXPECT(oracle->step(0).size() == 16);

    const std::string qpath = write_fused_gguf(dir, "fused_qwen4.gguf", {.pre = "qwen4"});
    const tona::Qwen4ExpModel mq(qpath);
    EXPECT(mq.chat_family() == tona::ChatFamily::Qwen4);
}

tona::Hparams read(const tona::test::TempDir& dir, bool sections) {
    GgufWriter w;
    write_keys(w, sections);
    const auto path = dir.path() / (sections ? "with.gguf" : "without.gguf");
    w.save(path);
    const tona::Gguf g(path.string());
    return tona::read_hparams(tona::Binder(g, "qwen4exp"));
}

void test_sections(const tona::test::TempDir& dir) {
    const tona::Hparams h = read(dir, true);
    // A fifth value does not fit the four sections and is dropped
    EXPECT(h.rope_sections[0] == 11 && h.rope_sections[1] == 11 && h.rope_sections[2] == 10 && h.rope_sections[3] == 0);
    EXPECT(h.ple_image_token == 7);
    const tona::MoeShape s = tona::moe_shape_of(h);
    EXPECT(s.ple_image_token == 7 && s.ple_ngram == 3 && s.ple_heads == 4 && s.qsa_interval == 2);
}

void test_no_sections(const tona::test::TempDir& dir) {
    const tona::Hparams h = read(dir, false);
    for (const uint32_t v : h.rope_sections) EXPECT(v == 0);
}

tona::Hparams read_cfg(const tona::test::TempDir& dir, const std::string& name, const HparamCfg& c) {
    GgufWriter w;
    write_keys(w, c);
    const auto path = dir.path() / name;
    w.save(path);
    const tona::Gguf g(path.string());
    return tona::read_hparams(tona::Binder(g, "qwen4exp"));
}

void test_ple_ngram2_and_malformed_hparams(const tona::test::TempDir& dir) {
    // ngram_size == 2 has a 2-element layer_multipliers vector: must not read index 2 out of bounds.
    HparamCfg n2;
    n2.ple_ngram = 2, n2.ple_heads_per_ngram = 4, n2.ple_mult = {5, 7};
    const tona::Hparams h = read_cfg(dir, "ngram2.gguf", n2);
    EXPECT(h.ple_mult[0] == 5 && h.ple_mult[1] == 7 && h.ple_mult[2] == 0);

    HparamCfg zero_dn;
    zero_dn.dn_k_heads = 0;
    EXPECT(tona::test::throws([&] { read_cfg(dir, "zero_dn.gguf", zero_dn); }));

    HparamCfg zero_kv;
    zero_kv.n_head_kv = 0;
    EXPECT(tona::test::throws([&] { read_cfg(dir, "zero_kv.gguf", zero_kv); }));

    HparamCfg zero_int;
    zero_int.full_attn_interval = 0;
    EXPECT(tona::test::throws([&] { read_cfg(dir, "zero_int.gguf", zero_int); }));

    HparamCfg bad_vocab0;
    bad_vocab0.ple_vocab = {10, 0, 10, 10}, bad_vocab0.ple_offsets = {0, 10, 10, 20};
    EXPECT(tona::test::throws([&] { read_cfg(dir, "bad_vocab0.gguf", bad_vocab0); }));

    HparamCfg bad_vocab_neg;
    bad_vocab_neg.ple_vocab = {10, -1, 10, 10}, bad_vocab_neg.ple_offsets = {0, 10, 9, 19};
    EXPECT(tona::test::throws([&] { read_cfg(dir, "bad_vocab_neg.gguf", bad_vocab_neg); }));

    HparamCfg bad_off_neg;
    bad_off_neg.ple_offsets = {-1, 9, 19, 29};
    EXPECT(tona::test::throws([&] { read_cfg(dir, "bad_off_neg.gguf", bad_off_neg); }));

    HparamCfg bad_dn_conv;
    bad_dn_conv.dn_conv = 1;
    EXPECT(tona::test::throws([&] { read_cfg(dir, "bad_dn_conv.gguf", bad_dn_conv); }));

    HparamCfg bad_ple_conv;
    bad_ple_conv.ple_conv = 1;
    EXPECT(tona::test::throws([&] { read_cfg(dir, "bad_ple_conv.gguf", bad_ple_conv); }));

    HparamCfg bad_rope_hi;
    bad_rope_hi.rope_dims = 256;
    EXPECT(tona::test::throws([&] { read_cfg(dir, "bad_rope_hi.gguf", bad_rope_hi); }));

    HparamCfg bad_rope_idx;
    bad_rope_idx.head_dim = 256, bad_rope_idx.rope_dims = 256;
    EXPECT(tona::test::throws([&] { read_cfg(dir, "bad_rope_idx.gguf", bad_rope_idx); }));

    HparamCfg bad_rope_odd;
    bad_rope_odd.rope_dims = 3;
    EXPECT(tona::test::throws([&] { read_cfg(dir, "bad_rope_odd.gguf", bad_rope_odd); }));
}

bool throws_with(const std::function<void()>& fn, const std::string& want) {
    try {
        fn();
    } catch (const std::exception& e) {
        return std::string(e.what()).contains(want);
    }
    return false;
}

void test_structural_hparams(const tona::test::TempDir& dir) {
    HparamCfg zero_layers;
    zero_layers.n_layer = 0;
    EXPECT(throws_with([&] { read_cfg(dir, "zero_layers.gguf", zero_layers); }, "block_count"));

    HparamCfg zero_experts;
    zero_experts.n_expert = 0, zero_experts.n_expert_used = 0;
    EXPECT(throws_with([&] { read_cfg(dir, "zero_experts.gguf", zero_experts); }, "expert_count"));

    HparamCfg zero_used;
    zero_used.n_expert_used = 0;
    EXPECT(throws_with([&] { read_cfg(dir, "zero_used.gguf", zero_used); }, "expert_used_count"));

    HparamCfg too_many_used;
    too_many_used.n_expert = 4, too_many_used.n_expert_used = 5;
    EXPECT(throws_with([&] { read_cfg(dir, "too_many_used.gguf", too_many_used); }, "expert_used_count"));

    HparamCfg neg_ratio;
    neg_ratio.compress_ratios = {0, -4, 0, 4};
    EXPECT(throws_with([&] { read_cfg(dir, "neg_ratio.gguf", neg_ratio); }, "non-negative"));

    HparamCfg no_qsa;
    no_qsa.n_layer = 2, no_qsa.full_attn_interval = 4, no_qsa.compress_ratios = {0, 0};
    EXPECT(throws_with([&] { read_cfg(dir, "no_qsa.gguf", no_qsa); }, "at least one QSA layer"));

    HparamCfg ple_oob;
    ple_oob.ple_layers = {4};
    EXPECT(throws_with([&] { read_cfg(dir, "ple_oob.gguf", ple_oob); }, "ple.layers"));

    HparamCfg ple_neg;
    ple_neg.ple_layers = {-1};
    EXPECT(throws_with([&] { read_cfg(dir, "ple_neg.gguf", ple_neg); }, "ple.layers"));

    HparamCfg ple_multi;
    ple_multi.ple_layers = {0, 1};
    EXPECT(throws_with([&] { read_cfg(dir, "ple_multi.gguf", ple_multi); }, "ple.layers"));
}

std::string write_mtp(const tona::test::TempDir& dir, const std::string& name, const tona::Hparams& h,
                      uint32_t n_expert, uint32_t n_used) {
    GgufWriter w;
    const std::string p = "qwen4exp.";
    w.header(0, 15);
    w.kv_str("general.architecture", "qwen4exp");
    w.kv_u32(p + "nextn_predict_layers", 1);
    w.kv_u32(p + "block_count", h.n_layer + 1);
    w.kv_u32(p + "embedding_length", h.d);
    w.kv_u32(p + "attention.head_count", h.n_head);
    w.kv_u32(p + "attention.head_count_kv", h.n_head_kv);
    w.kv_u32(p + "attention.key_length", h.head_dim);
    w.kv_u32(p + "expert_feed_forward_length", h.expert_ff);
    w.kv_u32(p + "expert_shared_feed_forward_length", h.shexp_ff);
    w.kv_u32(p + "hyper_connection.count", h.n_hc);
    w.kv_u32(p + "hyper_connection.low_rank", h.hc_rank);
    w.kv_u32(p + "attention.indexer.top_k", h.idx_top_k_gguf);
    w.kv_u32(p + "expert_count", n_expert);
    w.kv_u32(p + "expert_used_count", n_used);
    w.kv_f32(p + "rope.freq_base", 10000.0f);
    const auto path = dir.path() / name;
    w.save(path);
    return path.string();
}

void test_mtp_hparams(const tona::test::TempDir& dir) {
    tona::Hparams h = read(dir, false);
    h.idx_top_k_gguf = h.idx_top_k;

    const std::string p_zero = write_mtp(dir, "mtp_zero_used.gguf", h, 4, 0);
    EXPECT(throws_with([&] { tona::MtpHead(p_zero, h); }, "MTP: expert_used_count"));

    const std::string p_hi = write_mtp(dir, "mtp_too_many.gguf", h, 4, 5);
    EXPECT(throws_with([&] { tona::MtpHead(p_hi, h); }, "MTP: expert_used_count"));

    const std::string p_empty = write_mtp(dir, "mtp_zero_exp.gguf", h, 0, 0);
    EXPECT(throws_with([&] { tona::MtpHead(p_empty, h); }, "MTP: expert_used_count"));

    // Valid expert counts pass the hparam check and proceed to tensor binding
    const std::string p_ok = write_mtp(dir, "mtp_ok_hparams.gguf", h, 4, 2);
    EXPECT(throws_with([&] { tona::MtpHead(p_ok, h); }, "hc_attn_down_inject.weight"));
}

void test_tiled_row_split(const tona::test::TempDir& dir) {
    constexpr uint32_t kTonaQ6KT = 1019;  // 8-row tile-interleaved Q6_K (docs/use/tona-types.md)
    constexpr uint32_t kQ6K = 14;         // row-contiguous Q6_K

    // Merged ssm_beta_alpha [256, 8] passes Gguf tile validation (8 % 8 == 0), but splits at ra=4, rb=4 mid-tile.
    const std::string bad =
        write_fused_gguf(dir, "tiled_misaligned.gguf", {.d = 256, .nv = 4, .beta_alpha_type = kTonaQ6KT});
    EXPECT(throws_with([&] { (void)tona::load_model(bad); }, "8-row tile boundary"));

    // 8-row-aligned split (ra=8, rb=8) of TONA_Q6_K_T loads cleanly and dequantizes without OOB reads.
    const std::string ok_tiled =
        write_fused_gguf(dir, "tiled_aligned.gguf", {.d = 256, .nv = 8, .beta_alpha_type = kTonaQ6KT});
    const auto m = tona::load_model_as<tona::Qwen4ExpModel>(ok_tiled);
    const tona::Layer& dn = m->layers()[0];
    EXPECT(dn.beta->type == kTonaQ6KT && dn.alpha->type == kTonaQ6KT);
    EXPECT(dn.beta->dims == (std::vector<uint64_t>{256, 8}) && dn.alpha->dims == (std::vector<uint64_t>{256, 8}));
    EXPECT(dn.alpha->data == dn.beta->data + dn.beta->bytes);
    EXPECT(tona::ref::make_oracle(*m)->step(0).size() == 16);

    // Row-contiguous Q6_K allows non-multiple-of-8 splits (ra=4, rb=4).
    const std::string ok_q6k = write_fused_gguf(dir, "q6k_split.gguf", {.d = 256, .nv = 4, .beta_alpha_type = kQ6K});
    const auto mq = tona::load_model_as<tona::Qwen4ExpModel>(ok_q6k);
    EXPECT(mq->layers()[0].beta->dims == (std::vector<uint64_t>{256, 4}));
}

void test_u32_overflow_hparams(const tona::test::TempDir& dir) {
    HparamCfg ple_hpn_ov;
    ple_hpn_ov.ple_ngram = 3, ple_hpn_ov.ple_heads_per_ngram = 0x80000002u;
    EXPECT(throws_with([&] { read_cfg(dir, "ple_hpn_ov.gguf", ple_hpn_ov); }, "ple.heads_per_ngram"));

    HparamCfg ple_ng1;
    ple_ng1.ple_ngram = 1, ple_ng1.d = 0, ple_ng1.ple_dim = 0;
    EXPECT(throws_with([&] { read_cfg(dir, "ple_ng1.gguf", ple_ng1); }, "ple.ngram_size"));

    // 65536 * 65537 == 2^32 + 65536 wraps to 65536 in uint32_t.
    HparamCfg ple_wrap;
    ple_wrap.ple_ngram = 2, ple_wrap.ple_heads_per_ngram = 65536, ple_wrap.ple_dim = 65537, ple_wrap.d = 65536;
    EXPECT(throws_with([&] { read_cfg(dir, "ple_wrap.gguf", ple_wrap); }, "PLE: heads x row width != d"));

    // 65536 * 65536 == 2^32 wraps to 0 in uint32_t.
    HparamCfg ple_zero_wrap;
    ple_zero_wrap.ple_ngram = 2, ple_zero_wrap.ple_heads_per_ngram = 65536, ple_zero_wrap.ple_dim = 65536;
    ple_zero_wrap.d = 0;
    EXPECT(throws_with([&] { read_cfg(dir, "ple_zero_wrap.gguf", ple_zero_wrap); }, "PLE: heads x row width != d"));

    HparamCfg ple_zero_dim;
    ple_zero_dim.d = 0, ple_zero_dim.ple_dim = 0;
    EXPECT(throws_with([&] { read_cfg(dir, "ple_zero_dim.gguf", ple_zero_dim); }, "PLE: heads x row width != d"));

    // 0x10000001 * 16 == 2^32 + 16 wraps to 16 in uint32_t.
    HparamCfg dn_v_wrap;
    dn_v_wrap.dn_k_heads = 1, dn_v_wrap.dn_v_heads = 0x10000001u, dn_v_wrap.dn_head_dim = 16, dn_v_wrap.ssm_inner = 16;
    EXPECT(throws_with([&] { read_cfg(dir, "dn_v_wrap.gguf", dn_v_wrap); }, "ssm.inner_size"));

    HparamCfg dn_zero_hd;
    dn_zero_hd.dn_head_dim = 0, dn_zero_hd.ssm_inner = 0;
    EXPECT(throws_with([&] { read_cfg(dir, "dn_zero_hd.gguf", dn_zero_hd); }, "ssm.inner_size"));

    HparamCfg dn_k_ov;
    dn_k_ov.dn_k_heads = 0x10000001u, dn_k_ov.dn_v_heads = 0, dn_k_ov.dn_head_dim = 16, dn_k_ov.ssm_inner = 0;
    EXPECT(throws_with([&] { read_cfg(dir, "dn_k_ov.gguf", dn_k_ov); }, "ssm.inner_size"));

    tona::Hparams ov;
    ov.dn_k_heads = 0x10000001u, ov.dn_v_heads = 0x10000001u, ov.dn_head_dim = 16;
    EXPECT(tona::test::throws([&] { (void)ov.dn_k_dim(); }));
    EXPECT(tona::test::throws([&] { (void)ov.dn_v_dim(); }));
}

}  // namespace

int main() {
    return tona::test::run("qwen4exp_hparams", [] {
        const tona::test::TempDir dir("qwen4exp-hparams");
        test_sections(dir);
        test_no_sections(dir);
        test_fused_tensors(dir);
        test_tiled_row_split(dir);
        test_ple_ngram2_and_malformed_hparams(dir);
        test_structural_hparams(dir);
        test_mtp_hparams(dir);
        test_u32_overflow_hparams(dir);
    });
}
