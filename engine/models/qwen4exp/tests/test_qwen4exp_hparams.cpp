// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The hyperparameters of qwen4exp from the metadata alone (no tensors): the M-RoPE sections and the image token id of
// the PLE hash reach the Hparams and the MoeShape, and a file without sections leaves them 0.
#include <string>
#include <utility>
#include <vector>

#include "models/qwen4exp/qwen4exp.h"
#include "testing/test_support.h"

using tona::test::GgufWriter;

namespace {

// 4 layers, every 2nd one QSA (indexer block 4); d 8 = 4 PLE heads of 2
void write_keys(GgufWriter& w, bool sections, uint64_t n_tensors = 0, uint32_t n_layer = 4, const char* pre = nullptr) {
    const std::string p = "qwen4exp.";
    w.header(n_tensors, 36 + (sections ? 1u : 0u) + (pre ? 1u : 0u));
    w.kv_str("general.architecture", "qwen4exp");
    if (pre) w.kv_str("tokenizer.ggml.pre", pre);
    for (const auto& [k, v] : std::vector<std::pair<std::string, uint32_t>>{{"block_count", n_layer},
                                                                            {"embedding_length", 8},
                                                                            {"hyper_connection.count", 2},
                                                                            {"hyper_connection.low_rank", 2},
                                                                            {"full_attention_interval", 2},
                                                                            {"ssm.group_count", 2},
                                                                            {"ssm.time_step_rank", 4},
                                                                            {"ssm.state_size", 4},
                                                                            {"ssm.conv_kernel", 4},
                                                                            {"ssm.inner_size", 16},
                                                                            {"attention.head_count", 4},
                                                                            {"attention.head_count_kv", 2},
                                                                            {"attention.key_length", 4},
                                                                            {"attention.value_length", 4},
                                                                            {"rope.dimension_count", 4},
                                                                            {"attention.indexer.head_count", 4},
                                                                            {"attention.indexer.key_length", 128},
                                                                            {"attention.indexer.top_k", 8},
                                                                            {"expert_count", 4},
                                                                            {"expert_used_count", 2},
                                                                            {"expert_feed_forward_length", 4},
                                                                            {"expert_shared_feed_forward_length", 4},
                                                                            {"embedding_length_per_layer_input", 2},
                                                                            {"ple.ngram_size", 3},
                                                                            {"ple.heads_per_ngram", 2},
                                                                            {"ple.conv_kernel", 4},
                                                                            {"ple.eos_token_id", 1},
                                                                            {"ple.image_token_id", 7}})
        w.kv_u32(p + k, v);
    w.kv_f32(p + "attention.layer_norm_rms_epsilon", 1e-6f);
    w.kv_f32(p + "rope.freq_base", 10000.0f);
    std::vector<int32_t> ratios(n_layer, 0);
    for (uint32_t l = 1; l < n_layer; l += 2) ratios[l] = 4;
    w.kv_arr_i32(p + "attention.compress_ratios", ratios);
    w.kv_arr_i32(p + "ple.layers", {0});
    w.kv_arr_i32(p + "ple.layer_multipliers", {1, 2, 3});
    w.kv_arr_i32(p + "ple.head_vocab_sizes", {10, 10, 10, 10});
    w.kv_arr_i32(p + "ple.head_offsets", {0, 10, 20, 30});
    if (sections) w.kv_arr_i32(p + "rope.dimension_sections", {11, 11, 10, 0, 99});
}

struct TensorEntry {
    std::string name;
    std::vector<uint64_t> dims;
};

void add_layer_tensors(std::vector<TensorEntry>& ts, uint32_t l) {
    const std::string s = "blk." + std::to_string(l) + ".";
    for (const char* kind : {"attn", "ffn"}) {
        ts.push_back({s + "hc_" + kind + "_norm.weight", {16}});
        ts.push_back({s + "hc_" + kind + "_down_inject.weight", {16, 4}});
        ts.push_back({s + "hc_" + kind + "_up.weight", {2, 16}});
    }
    if (l % 2 == 0) {
        ts.push_back({s + "attn_qkv_gate.weight", {8, 48}});
        ts.push_back({s + "ssm_beta_alpha.weight", {8, 8}});
        ts.push_back({s + "ssm_conv1d.weight", {4, 32}});
        ts.push_back({s + "ssm_dt.bias", {4}});
        ts.push_back({s + "ssm_a", {4}});
        ts.push_back({s + "ssm_norm.weight", {4}});
        ts.push_back({s + "ssm_out.weight", {16, 8}});
    } else {
        ts.push_back({s + "attn_q.weight", {8, 32}});
        ts.push_back({s + "attn_k.weight", {8, 8}});
        ts.push_back({s + "attn_v.weight", {8, 8}});
        ts.push_back({s + "attn_output.weight", {16, 8}});
        ts.push_back({s + "attn_q_norm.weight", {4}});
        ts.push_back({s + "attn_k_norm.weight", {4}});
        ts.push_back({s + "indexer.q_proj.weight", {8, 512}});
        ts.push_back({s + "indexer.k_proj.weight", {8, 128}});
        ts.push_back({s + "indexer.q_norm.weight", {128}});
        ts.push_back({s + "indexer.k_norm.weight", {128}});
    }
    ts.push_back({s + "ffn_gate_inp.weight", {8, 4}});
    ts.push_back({s + "ffn_gate_exps.weight", {8, 4, 4}});
    ts.push_back({s + "ffn_up_exps.weight", {8, 4, 4}});
    ts.push_back({s + "ffn_down_exps.weight", {4, 8, 4}});
    ts.push_back({s + "ffn_gate_inp_shexp.weight", {8}});
    ts.push_back({s + "ffn_gate_shexp.weight", {8, 4}});
    ts.push_back({s + "ffn_up_shexp.weight", {8, 4}});
    ts.push_back({s + "ffn_down_shexp.weight", {4, 8}});
    if (l == 0) {
        ts.push_back({s + "ple_key.weight", {8, 16}});
        ts.push_back({s + "ple_value.weight", {8, 8}});
        ts.push_back({s + "ple_conv1d.weight", {4, 16}});
        ts.push_back({s + "ple_norm_key.weight", {16}});
        ts.push_back({s + "ple_norm_query.weight", {16}});
        ts.push_back({s + "ple_norm_conv.weight", {16}});
    }
}

void test_fused_tensors(const tona::test::TempDir& dir) {
    std::vector<TensorEntry> ts = {{"token_embd.weight", {8, 16}},   {"output.weight", {8, 16}},
                                   {"output_hc_norm.weight", {16}},  {"output_hc_down.weight", {16, 2}},
                                   {"output_hc_up.weight", {2, 16}}, {"per_layer_token_embd.weight", {2, 40}}};
    add_layer_tensors(ts, 0);
    add_layer_tensors(ts, 1);
    GgufWriter w;
    write_keys(w, true, ts.size(), 2);
    uint64_t off = 0;
    for (const auto& t : ts) {
        w.tensor(t.name, t.dims, 0, off);
        uint64_t elems = 1;
        for (uint64_t d : t.dims) elems *= d;
        off = (off + elems * 4 + 31) / 32 * 32;
    }
    w.align();
    w.b.resize(w.b.size() + (size_t)off, 0);
    const auto path = dir.path() / "fused.gguf";
    w.save(path);
    const tona::Qwen4ExpModel m(tona::Gguf(path.string()));
    EXPECT(m.chat_family() == tona::ChatFamily::Qwen3Coder);
    const tona::Layer& dn = m.layers()[0];
    EXPECT(dn.gr_attn.down->dims == (std::vector<uint64_t>{16, 2}) &&
           dn.gr_attn.inject->dims == (std::vector<uint64_t>{16, 2}));
    EXPECT(dn.gr_attn.inject->data == dn.gr_attn.down->data + dn.gr_attn.down->bytes);
    EXPECT(dn.qkv->dims == (std::vector<uint64_t>{8, 32}) && dn.gate->dims == (std::vector<uint64_t>{8, 16}));
    EXPECT(dn.gate->data == dn.qkv->data + dn.qkv->bytes);
    EXPECT(dn.beta->dims == (std::vector<uint64_t>{8, 4}) && dn.alpha->dims == (std::vector<uint64_t>{8, 4}));
    EXPECT(dn.alpha->data == dn.beta->data + dn.beta->bytes);

    GgufWriter wq;
    write_keys(wq, true, ts.size(), 2, "qwen4");
    uint64_t qoff = 0;
    for (const auto& t : ts) {
        wq.tensor(t.name, t.dims, 0, qoff);
        uint64_t elems = 1;
        for (uint64_t d : t.dims) elems *= d;
        qoff = (qoff + elems * 4 + 31) / 32 * 32;
    }
    wq.align();
    wq.b.resize(wq.b.size() + (size_t)qoff, 0);
    const auto qpath = dir.path() / "fused_qwen4.gguf";
    wq.save(qpath);
    const tona::Qwen4ExpModel mq(tona::Gguf(qpath.string()));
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

}  // namespace

int main() {
    return tona::test::run("qwen4exp_hparams", [] {
        const tona::test::TempDir dir("qwen4exp-hparams");
        test_sections(dir);
        test_no_sections(dir);
        test_fused_tensors(dir);
    });
}
