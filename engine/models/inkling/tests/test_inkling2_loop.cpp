// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The inkling2_loop model module on a tiny hand-written file (F32 weights): binding of local and global layers and of
// the loop controllers, the visit list, the weight plan, and refusals of a wrong shape, an unknown tensor, a loop that
// does not fit the blocks and a model with RoPE. The real file is checked by tona-model, see the measurement notes.
#include <cmath>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "models/inkling/inkling2_loop.h"
#include "models/inkling/ref/ref_inkling2_loop.h"
#include "models/model_registry.h"
#include "models/ref/ref.h"
#include "testing/test_support.h"

using tona::test::GgufWriter;
using tona::test::throws;

namespace {

using Dims = std::vector<uint64_t>;
using Spec = std::vector<std::pair<std::string, Dims>>;

// d 8, 6 layers (pattern: local local global local local global), 2 query heads and 1 KV head of 4, window 4, relative
// rank 2, convolution 3, depth blocks of 2 layers, 4 experts (top 2, ff 3), core layers 2 and 3 run three times.
constexpr uint64_t D = 8, VOCAB = 20, REAL = 18, HEADS = 2, HD = 4, KV = 4, WIN = 4, REL = 2, CONV = 3, E = 4, FF = 3,
                   RANK = 2, LAYERS = 6;
const bool LOCAL[LAYERS] = {true, true, false, true, true, false};

void add_layer(Spec& s, uint32_t l, bool core) {
    const std::string p = "blk." + std::to_string(l) + ".";
    const bool local = LOCAL[l];
    s.push_back({p + "attn_q.weight", {D, HEADS * HD}});
    s.push_back({p + "attn_k.weight", {D, KV}});
    s.push_back({p + "attn_v.weight", {D, KV}});
    s.push_back({p + "attn_output.weight", {HEADS * HD, D}});
    s.push_back({p + "attn_gate.weight", {D, HEADS * HD}});
    s.push_back({p + "attn_q_clip.weight", {HD, HEADS}});
    s.push_back({p + "attn_sink_proj.weight", {D, HEADS}});
    s.push_back({p + "attn_rel.weight", {D, REL * HEADS}});
    s.push_back({p + "attn_rel_bias.weight", {REL, WIN}});
    s.push_back({p + "attn_rel_clip.weight", {REL, HEADS}});
    s.push_back({p + "attn_k_conv.weight", {CONV, KV}});
    s.push_back({p + "attn_v_conv.weight", {CONV, KV}});
    s.push_back({p + "attn_post_conv.weight", {CONV, D}});
    s.push_back({p + "ffn_post_conv.weight", {CONV, D}});
    if (local) {
        s.push_back({p + "attn_norm.weight", {D}});
    } else {
        for (const char* n : {"attn_q_inp_norm", "attn_k_inp_norm", "attn_v_inp_norm"})
            s.push_back({p + n + std::string(".weight"), {D}});
        s.push_back({p + "attn_k_conv_proj.weight", {D, CONV * 1}});
        s.push_back({p + "attn_v_conv_proj.weight", {D, CONV * 1}});
    }
    if (l > 0) s.emplace_back(p + "attn_res_query.weight", local ? Dims{D} : Dims{D, 3});
    s.push_back({p + "ffn_res_query.weight", {D}});
    s.push_back({p + "ffn_norm.weight", {D}});
    s.push_back({p + "ffn_gate_inp.weight", {D, E}});
    s.push_back({p + "exp_probs_b.bias", {E}});
    s.push_back({p + "ffn_gate_up_exps.weight", {D, 2 * FF, E}});
    s.push_back({p + "ffn_down_exps.weight", {FF, D, E}});
    if (!core) return;
    s.push_back({p + "loop_msg_query.weight", {D, 4}});
    for (const char* c : {"q", "k", "v", "ffn"}) {
        const std::string n = p + "loop_" + c + "_ctrl_";
        s.push_back({n + "down.weight", {2 * D, RANK}});
        s.push_back({n + "gain.weight", {RANK, D}});
        s.push_back({n + "forget.weight", {RANK, D}});
    }
}

Spec tiny_tensors() {
    Spec s{{"token_embd.weight", {D, VOCAB}},
           {"token_embd_norm.weight", {D}},
           {"output_norm.weight", {D}},
           {"output_res_query.weight", {D}},
           {"output.weight", {D, VOCAB}}};
    for (uint32_t l = 0; l < LAYERS; l++) add_layer(s, l, l == 2 || l == 3);
    return s;
}

struct Keys {
    uint32_t rope_dims = 0;
    uint32_t loop_start = 2, loop_end = 4, loop_count = 3;
    bool random = false;  // small pseudo-random F32 weights instead of zeros, for the oracle
};

std::string write_model(const tona::test::TempDir& dir, const std::string& file, const Spec& tensors,
                        const Keys& k = {}) {
    GgufWriter w;
    const std::string a = "inkling2_loop.";
    w.header(tensors.size(), 37);
    w.kv_str("general.architecture", "inkling2_loop");
    w.kv_u32(a + "block_count", LAYERS);
    w.kv_u32(a + "context_length", 4096);
    w.kv_u32(a + "embedding_length", D);
    w.kv_arr_i32(a + "attention.head_count", std::vector<int32_t>(LAYERS, HEADS));
    w.kv_arr_i32(a + "attention.head_count_kv", std::vector<int32_t>(LAYERS, 1));
    w.kv_f32(a + "attention.layer_norm_rms_epsilon", 1e-6f);
    w.kv_u32(a + "attention.key_length", HD);
    w.kv_u32(a + "attention.value_length", HD);
    w.kv_u32(a + "attention.key_length_swa", HD);
    w.kv_u32(a + "attention.value_length_swa", HD);
    w.kv_u32(a + "expert_count", E);
    w.kv_u32(a + "expert_used_count", 2);
    w.kv_u32(a + "expert_feed_forward_length", FF);
    w.kv_u32(a + "vocab_size", VOCAB);
    w.kv_u32(a + "vocab_size_unpadded", REAL);
    w.kv_u32(a + "rope.dimension_count", k.rope_dims);
    w.kv_u32(a + "attention.sliding_window", WIN);
    std::vector<int32_t> pattern;
    for (bool b : LOCAL) pattern.push_back(b);
    w.kv_arr_i32(a + "attention.sliding_window_pattern", pattern);
    w.kv_u32(a + "shortconv.l_cache", CONV);
    w.kv_f32(a + "expert_weights_scale", 8.0f);
    w.kv_f32(a + "activation.situ_beta", 4.0f);
    w.kv_f32(a + "activation.situ_linear_beta", 25.0f);
    w.kv_u32(a + "attn_res.block_size", 2);
    w.kv_f32(a + "final_logit_softcapping", 30.0f);
    w.kv_u32(a + "attention.relative_length", REL);
    w.kv_u32(a + "attention.relative_extent", WIN);
    w.kv_f32(a + "attention.qk_clip", 22.6f);
    w.kv_f32(a + "attention.relative_clip", 8.0f);
    w.kv_u32(a + "attention.log_scale_floor", 8192);
    w.kv_f32(a + "attention.log_scale_alpha", 0.1f);
    w.kv_u32(a + "loop.start", k.loop_start);
    w.kv_u32(a + "loop.end", k.loop_end);
    w.kv_u32(a + "loop.count", k.loop_count);
    w.kv_u32(a + "loop.gate_rank", RANK);
    w.kv_bool(a + "loop.varying", false);
    w.kv_u32("general.quantization_version", 2);
    uint64_t off = 0;
    for (const auto& [n, d] : tensors) {
        uint64_t el = 1;
        for (uint64_t x : d) el *= x;
        w.tensor(n, d, 0, off);
        off += (el * 4 + 31) / 32 * 32;
    }
    w.align();
    uint32_t lcg = 12345;
    for (const auto& [n, d] : tensors) {
        uint64_t el = 1;
        for (uint64_t x : d) el *= x;
        const size_t at = w.b.size();
        w.b.resize(at + (el * 4 + 31) / 32 * 32, 0);
        for (uint64_t i = 0; k.random && i < el; i++) {
            lcg = lcg * 1664525u + 1013904223u;
            const float v = ((lcg >> 8) % 2001) / 2000.0f - 0.5f;  // [-0.5, 0.5]
            std::memcpy(&w.b[at + i * 4], &v, 4);
        }
    }
    const std::string path = (dir.path() / file).string();
    w.save(path);
    return path;
}

void test_layers(const tona::Inkling2LoopModel& m) {
    for (uint32_t l = 0; l < LAYERS; l++) {
        const auto& L = m.layers()[l];
        EXPECT(L.local == LOCAL[l] && (L.attn_norm != nullptr) == LOCAL[l] && (L.q_inp_norm != nullptr) != LOCAL[l]);
        EXPECT((L.attn_res_query != nullptr) == (l > 0) && (L.k_conv_proj != nullptr) != LOCAL[l]);
        EXPECT((L.loop.msg_query != nullptr) == (l == 2 || l == 3));
        EXPECT(L.moe.router && L.moe.router_bias && L.moe.gate_exps && !L.moe.up_exps && L.moe.down_exps);
    }
    EXPECT(m.layers()[2].loop.down[3] && m.layers()[2].loop.gain[0] && !m.layers()[1].loop.down[0]);
}

void test_binding(const tona::test::TempDir& dir) {
    const auto base = tona::load_model(write_model(dir, "ok.gguf", tiny_tensors()));
    const auto& m = tona::model_as<tona::Inkling2LoopModel>(*base);
    const auto& h = m.hp();
    EXPECT(m.arch() == tona::ArchId::Inkling2Loop && h.n_layer == LAYERS && h.vocab == VOCAB && h.vocab_real == REAL);
    EXPECT(m.dims().vocab == REAL && m.dims().d_model == D && m.dims().native_context == 4096);
    test_layers(m);
    EXPECT(m.chat_family() == tona::ChatFamily::Inkling && m.mtp_source() == tona::MtpSource::None);
    EXPECT(m.moe_shape().n_layer == LAYERS && m.moe_shape().n_expert == E && m.moe_shape().n_expert_used == 2);
    EXPECT(m.describe().contains("10 visits"));
}

// Visits: layers 0 1, the core 2 3 three times, then 4 5
void test_visits(const tona::test::TempDir& dir) {
    const auto base = tona::load_model(write_model(dir, "ok.gguf", tiny_tensors()));
    const auto& h = tona::model_as<tona::Inkling2LoopModel>(*base).hp();
    const uint32_t layer[] = {0, 1, 2, 3, 2, 3, 2, 3, 4, 5}, pass[] = {0, 0, 0, 0, 1, 1, 2, 2, 0, 0};
    EXPECT(h.n_visits() == 10);
    for (uint32_t v = 0; v < 10; v++) EXPECT(h.layer_of_visit(v) == layer[v] && h.pass_of_visit(v) == pass[v]);
    // Global layers are 2 (three visits) and 5 (one)
    EXPECT(h.n_global_visits() == 4);
    // The schedule: slots 0 1 for the prelude, 2 3 for the first core pass, 6 7 and 8 9 for the later passes, 4 5 for
    // the tail; the messages and the restart of a pass belong to the later passes only; blocks of 2 start at layers 0 2
    // 4
    const auto list = h.schedule();
    const uint32_t slot[] = {0, 1, 2, 3, 6, 7, 8, 9, 4, 5};
    EXPECT(list.size() == 10);
    for (uint32_t v = 0; v < 10; v++) {
        EXPECT(list[v].index == v && list[v].layer == layer[v] && list[v].slot == slot[v] && list[v].pass == pass[v]);
        EXPECT(list[v].in_core == (v >= 2 && v < 8) && list[v].messages == (v >= 4 && v < 8));
        EXPECT(list[v].starts_pass == (v == 4 || v == 6) && list[v].pushes_block == (layer[v] % 2 == 0));
    }
}

// The schedule against the visits the CPU oracle ran in one step (the oracle keeps its own plan inline, so a mistake in
// either shows here): layer, slot, pass, messages, pass restart and the block that was really pushed
void test_schedule_matches_oracle(const tona::test::TempDir& dir) {
    const auto base = tona::load_model(write_model(dir, "ok.gguf", tiny_tensors()));
    const auto& model = tona::model_as<tona::Inkling2LoopModel>(*base);
    tona::ref::Inkling2Oracle oracle(model);
    tona::ref::Trace trace;
    oracle.step(1, &trace);
    const auto list = model.hp().schedule();
    EXPECT(trace.visits.size() == list.size());
    for (size_t v = 0; v < list.size() && v < trace.visits.size(); v++) {
        const auto& o = trace.visits[v];
        const auto& s = list[v];
        EXPECT(o.layer == s.layer && o.slot == s.slot && o.pass == s.pass && o.messages == s.messages);
        EXPECT(o.starts_pass == s.starts_pass && o.pushed_block == s.pushes_block);
    }
}

// The int8 KV rounding needs head groups of 32; a head size of 4 is refused instead of read past its end
void test_oracle_kv8_refusal(const tona::test::TempDir& dir) {
    const auto base = tona::load_model(write_model(dir, "ok.gguf", tiny_tensors()));
    const auto& model = tona::model_as<tona::Inkling2LoopModel>(*base);
    EXPECT(throws([&] { tona::ref::Inkling2Oracle(model, true); }));
    tona::ref::Inkling2Oracle off(model, false);
    EXPECT(off.pos() == 0);
}

void test_plan(const tona::test::TempDir& dir) {
    const auto base = tona::load_model(write_model(dir, "ok.gguf", tiny_tensors()));
    const tona::WeightPlan w = base->plan();
    const uint64_t exp_layer = (D * 2 * FF * E + FF * D * E) * 4ull;  // bytes of the experts of one layer
    EXPECT(w.experts == exp_layer * LAYERS && w.embedding == D * VOCAB * 4);
    EXPECT(w.experts_per_token == exp_layer / E * 2 * 10);  // 10 visits, 2 experts each
    EXPECT(w.dense_lm_head == D * VOCAB * 4 && w.dense > w.dense_lm_head);
}

void test_refusals(const tona::test::TempDir& dir) {
    Spec bad = tiny_tensors();
    bad[5].second = {D, 3};  // wrong shape of a layer-0 tensor
    EXPECT(throws([&] { tona::load_model(write_model(dir, "shape.gguf", bad)); }));
    Spec extra = tiny_tensors();
    extra.push_back({"blk.0.surprise.weight", {D}});
    EXPECT(throws([&] { tona::load_model(write_model(dir, "extra.gguf", extra)); }));
    Spec missing = tiny_tensors();
    missing.pop_back();
    EXPECT(throws([&] { tona::load_model(write_model(dir, "missing.gguf", missing)); }));
    Keys rope;
    rope.rope_dims = 4;
    EXPECT(throws([&] { tona::load_model(write_model(dir, "rope.gguf", tiny_tensors(), rope)); }));
    // The core must start and end on a block border (blocks of 2): [3, 4) does not
    Keys odd;
    odd.loop_start = 3;
    EXPECT(throws([&] { tona::load_model(write_model(dir, "odd.gguf", tiny_tensors(), odd)); }));
    Keys once;
    once.loop_count = 1;
    EXPECT(throws([&] { tona::load_model(write_model(dir, "once.gguf", tiny_tensors(), once)); }));
}

// A drafter of a looped model taps visits, not physical layers: the published DSpark drafter of Inkling 2 Mini (24
// layers, 48 visits) has target_layers 5 23 41 48, where 48 is the state after the output norm
void test_drafter_taps(const tona::test::TempDir& dir) {
    const auto base = tona::load_model(write_model(dir, "ok.gguf", tiny_tensors()));
    EXPECT(base->dims().n_layer == LAYERS && base->drafter_taps() == 11);  // 10 visits and the final state
}

void test_loop_bounds(const tona::test::TempDir& dir) {
    // Overflowing and out-of-range loop.count values must be rejected before n_visits() wraps uint32_t.
    for (uint32_t bad_count : {65u, 0x80000001u, 0xFFFFFFFFu}) {
        Keys k;
        k.loop_count = bad_count;
        EXPECT(throws([&] { tona::load_model(write_model(dir, "loop_hi.gguf", tiny_tensors(), k)); }));
    }
    // total_visits > 1024 (20 + 63 * 16 = 1028) must be rejected even when loop.count <= 64.
    {
        GgufWriter w;
        const std::string a = "inkling2_loop.";
        constexpr uint32_t kLayers = 20;
        w.header(0, 36);
        w.kv_str("general.architecture", "inkling2_loop");
        w.kv_u32(a + "block_count", kLayers);
        w.kv_u32(a + "context_length", 4096);
        w.kv_u32(a + "embedding_length", D);
        w.kv_arr_i32(a + "attention.head_count", std::vector<int32_t>(kLayers, HEADS));
        w.kv_arr_i32(a + "attention.head_count_kv", std::vector<int32_t>(kLayers, 1));
        w.kv_f32(a + "attention.layer_norm_rms_epsilon", 1e-6f);
        w.kv_u32(a + "attention.key_length", HD);
        w.kv_u32(a + "attention.value_length", HD);
        w.kv_u32(a + "attention.key_length_swa", HD);
        w.kv_u32(a + "attention.value_length_swa", HD);
        w.kv_u32(a + "expert_count", E);
        w.kv_u32(a + "expert_used_count", 2);
        w.kv_u32(a + "expert_feed_forward_length", FF);
        w.kv_u32(a + "vocab_size", VOCAB);
        w.kv_u32(a + "vocab_size_unpadded", REAL);
        w.kv_u32(a + "rope.dimension_count", 0);
        w.kv_u32(a + "attention.sliding_window", WIN);
        w.kv_arr_i32(a + "attention.sliding_window_pattern", std::vector<int32_t>(kLayers, 1));
        w.kv_u32(a + "shortconv.l_cache", CONV);
        w.kv_f32(a + "expert_weights_scale", 8.0f);
        w.kv_f32(a + "activation.situ_beta", 4.0f);
        w.kv_f32(a + "activation.situ_linear_beta", 25.0f);
        w.kv_u32(a + "attn_res.block_size", 2);
        w.kv_f32(a + "final_logit_softcapping", 30.0f);
        w.kv_u32(a + "attention.relative_length", REL);
        w.kv_u32(a + "attention.relative_extent", WIN);
        w.kv_f32(a + "attention.qk_clip", 22.6f);
        w.kv_f32(a + "attention.relative_clip", 8.0f);
        w.kv_u32(a + "attention.log_scale_floor", 8192);
        w.kv_f32(a + "attention.log_scale_alpha", 0.1f);
        w.kv_u32(a + "loop.start", 2);
        w.kv_u32(a + "loop.end", 18);
        w.kv_u32(a + "loop.count", 64);
        w.kv_u32(a + "loop.gate_rank", RANK);
        w.kv_bool(a + "loop.varying", false);
        const std::string path = (dir.path() / "visits_hi.gguf").string();
        w.save(path);
        EXPECT(throws([&] { tona::load_model(path); }));
    }
    // Direct Inkling2Hparams arithmetic must use uint64_t intermediates without uint32_t wraparound.
    {
        tona::Inkling2Hparams h;
        h.n_layer = 6;
        h.loop_start = 2;
        h.loop_end = 4;
        h.loop_count = 0x80000001u;
        EXPECT(throws([&] { (void)h.n_visits(); }));
        EXPECT(h.layer_of_visit(0) == 0 && h.pass_of_visit(0) == 0);
        EXPECT(h.layer_of_visit(2) == 2 && h.pass_of_visit(2) == 0);
        EXPECT(h.layer_of_visit(4) == 2 && h.pass_of_visit(4) == 1);
        EXPECT(h.layer_of_visit(5) == 3 && h.pass_of_visit(5) == 1);
    }
}

// The CPU oracle on random weights: finite logits of the real vocabulary, -inf on the padding, the same logits after a
// reset, a trace with the named tensors, more tokens than the window (4) holds
void test_oracle(const tona::test::TempDir& dir) {
    Keys k;
    k.random = true;
    const auto base = tona::load_model(write_model(dir, "random.gguf", tiny_tensors(), k));
    const auto oracle = tona::ref::make_oracle(*base);
    EXPECT(oracle->pos() == 0 && oracle->max_ctx() == 4096);
    std::vector<std::vector<float>> first;
    first.reserve(12);
    tona::ref::Trace trace;
    trace.want_named = true;
    for (int32_t t = 0; t < 12; t++) first.push_back(oracle->step(t % 7, t == 11 ? &trace : nullptr));
    EXPECT(oracle->pos() == 12 && first[11].size() == VOCAB && !trace.named.empty() && !trace.experts.empty());
    bool finite = true, padded = true, varies = false;
    for (const auto& row : first) {
        for (uint32_t i = 0; i < REAL; i++) finite &= std::isfinite(row[i]);
        for (uint32_t i = REAL; i < VOCAB; i++) padded &= std::isinf(row[i]) && row[i] < 0;
        varies |= row[0] != row[1];
    }
    EXPECT(finite && padded && varies);
    (*oracle).reset();
    EXPECT(oracle->pos() == 0);
    for (int32_t t = 0; t < 12; t++) EXPECT(oracle->step(t % 7) == first[t]);

    // step_embed bypasses tok_embd_norm: feeding rms_norm(tok_embd[2], tok_embd_norm) matches step(2) bit-identically,
    // whereas feeding raw tok_embd[2] differs because tok_embd_norm is not applied to image rows.
    const auto& im = tona::model_as<tona::Inkling2LoopModel>(*base);
    const std::vector<float> raw = tona::ref::dequant(*im.tok_embd(), 2, im.hp().d);
    std::vector<float> normed = raw;
    const std::vector<float> norm_w = tona::ref::dequant_all(*im.tok_embd_norm());
    tona::ref::rms_norm(normed.data(), im.hp().d, im.hp().rms_eps, norm_w.data());
    (*oracle).reset();
    const std::vector<float> from_normed = oracle->step_image_row(normed.data(), static_cast<int>(im.hp().d));
    (*oracle).reset();
    const std::vector<float> from_raw = oracle->step_image_row(raw.data(), static_cast<int>(im.hp().d));
    EXPECT(oracle->supports_image_rows());
    (*oracle).reset();
    const std::vector<float> ref_tok2 = oracle->step(2);
    EXPECT(from_normed == ref_tok2);
    EXPECT(from_raw != ref_tok2);
    EXPECT(throws([&] { (void)oracle->step_image_row(raw.data(), static_cast<int>(im.hp().d) + 1); }));
}

}  // namespace

int main() {
    return tona::test::run("inkling2_loop", [] {
        const tona::test::TempDir dir("inkling2_loop");
        test_binding(dir);
        test_visits(dir);
        test_schedule_matches_oracle(dir);
        test_oracle_kv8_refusal(dir);
        test_plan(dir);
        test_refusals(dir);
        test_loop_bounds(dir);
        test_drafter_taps(dir);
        test_oracle(dir);
    });
}
