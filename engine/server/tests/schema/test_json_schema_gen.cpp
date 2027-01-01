// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// End-to-end Generator tests for JSON Schema logit masking: greedy, sampled, MTP speculation, thinking-mode deferral,
// forced thinking close, assistant prefill, and bit-exact unconstrained behavior.
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "gguf/tokenizer.h"
#include "models/chat/chat_format.h"
#include "models/model_registry.h"
#include "server/generator.h"
#include "server/schema/json_schema_compile.h"
#include "server/tests/scheduler/preempt_fixture.h"
#include "testing/lilicorr_fixture.h"
#include "testing/test_support.h"

using tona::server::Generator;
using tona::server::json;
using tona::server::Sampling;
using tona::server::schema::compile_json_schema;
using tona::test::GgufWriter;
using tona::test::TempDir;
using tona::test::lc::D;
using tona::test::lc::LATENT;
using tona::test::lc::SHEXP;
using tona::test::lc::Spec;
using tona::test::lc::write_tensors;
using tona::test::preempt::PreemptBackend;

namespace {

constexpr int32_t kEosId = 15;
constexpr int32_t kThinkEndId = 14;
constexpr int32_t kNoiseId = 13;

// Tiny model whose vocabulary holds exact JSON pieces, a </think> close token, a prose noise token, and <|im_end|>.
std::string write_json_bolt(const TempDir& dir) {
    const std::vector<std::string> toks = {"{",     "\"ok\":", "true",     "false",     "}",          ",",
                                           "ok\":", "\"",      "hi",       "!",         "thinking..", "still",
                                           "more",  "PROSE",   "</think>", "<|im_end|>"};
    std::vector<int32_t> ttypes(toks.size(), 1);
    ttypes[kThinkEndId] = 4;  // T_USER (matches real Qwen/Nemotron </think>)
    ttypes[kEosId] = 3;       // T_CONTROL
    const uint64_t V = toks.size();
    const Spec s{{"token_embd.weight", {D, V}},
                 {"output_norm.weight", {D}},
                 {"output.weight", {D, V}},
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
    w.kv_u32("nemotron_h_moe.vocab_size", V);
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
    w.kv_u32("tokenizer.ggml.eos_token_id", kEosId);
    w.kv_u32("tokenizer.ggml.bos_token_id", 1);
    write_tensors(w, s, {}, 77);
    const std::string path = (dir.path() / "json_bolt.gguf").string();
    w.save(path);
    return path;
}

struct Harness {
    TempDir dir{"json_schema_gen"};
    std::unique_ptr<tona::ModelBase> model;
    std::unique_ptr<tona::Tokenizer> tok;
    const tona::server::ChatFormat* chat = nullptr;

    Harness() {
        model = tona::load_model(write_json_bolt(dir));
        tok = std::make_unique<tona::Tokenizer>(model->gguf());
        chat = &tona::server::chat_format(model->chat_family());
    }
};

json simple_bool_schema() {
    return json::parse(R"({
        "type": "object",
        "additionalProperties": false,
        "required": ["ok"],
        "properties": {"ok": {"type": "boolean"}}
    })");
}

std::vector<float> adversarial_row() {
    std::vector<float> r(16, 0.0f);
    r[kNoiseId] = 50.0f;  // prose noise strongly preferred unless masked out
    r[kEosId] = 40.0f;    // premature EOS strongly preferred unless masked out
    r[2] = 5.0f;          // "true" preferred over "false"
    return r;
}

std::string decode_tokens(const tona::Tokenizer& tok, const std::vector<int32_t>& ids) {
    std::string s;
    for (const int32_t t : ids) s += tok.decode(t);
    return s;
}

void test_greedy_and_sampled_with_and_without_mtp(Harness& h) {
    const auto cs = compile_json_schema(simple_bool_schema());
    for (const bool mtp : {false, true}) {
        for (const float temp : {0.0f, 0.8f}) {
            PreemptBackend be(1, 16, 128, mtp);
            be.flat_row = adversarial_row();
            Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
            gen.prefill({0, 1});
            Sampling smp;
            smp.temperature = temp, smp.seed = 42, smp.mark = temp > 0.0f, smp.schema = cs;
            std::vector<int32_t> out;
            const auto why = gen.generate(32, [&](int32_t t) { return out.push_back(t), true; }, smp);
            EXPECT(why == tona::server::Stop::eos);
            const json parsed = json::parse(decode_tokens(*h.tok, out));
            EXPECT(parsed.is_object() && parsed.size() == 1 && parsed.at("ok").is_boolean());
            if (temp <= 0.0f) EXPECT(parsed.at("ok").get<bool>());
        }
    }
}

void test_thinking_mode_and_forced_budget_close(Harness& h) {
    const auto cs = compile_json_schema(simple_bool_schema());
    // Thinking mode: model emits unconstrained reasoning tokens until think_budget forces </think>,
    // after which JSON schema masking activates immediately on the first answer token.
    for (const bool mtp : {false, true}) {
        PreemptBackend be(1, 16, 128, mtp);
        be.flat_row = adversarial_row();
        Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
        gen.prefill({0, 1});
        Sampling smp;
        smp.temperature = 0.0f, smp.start_in_think = true, smp.think_budget = 3, smp.schema = cs;
        std::vector<int32_t> out;
        const auto why = gen.generate(40, [&](int32_t t) { return out.push_back(t), true; }, smp);
        EXPECT(why == tona::server::Stop::eos);
        const std::string full = decode_tokens(*h.tok, out);
        const size_t pos = full.find("</think>");
        EXPECT(pos != std::string::npos);
        // Before </think>: unconstrained PROSE tokens were emitted
        EXPECT(full.substr(0, pos).contains("PROSE"));
        // After </think>: strictly valid JSON conforming to schema
        const json parsed = json::parse(full.substr(pos + 8));
        EXPECT(parsed.is_object() && parsed.at("ok").get<bool>());
    }
}

void test_assistant_prefill_and_unconstrained_unchanged(Harness& h) {
    const auto cs = compile_json_schema(simple_bool_schema());
    PreemptBackend be(1, 16, 128, false);
    be.flat_row = adversarial_row();
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    gen.prefill({0, 1});
    Sampling smp;
    smp.temperature = 0.0f, smp.schema = cs, smp.schema_prefill = R"({"ok":)";
    std::vector<int32_t> out;
    const auto why = gen.generate(16, [&](int32_t t) { return out.push_back(t), true; }, smp);
    EXPECT(why == tona::server::Stop::eos);
    const json parsed = json::parse(smp.schema_prefill + decode_tokens(*h.tok, out));
    EXPECT(parsed.is_object() && parsed.at("ok").get<bool>());

    // Unconstrained generation stays bit-identical (picks highest-logit PROSE token directly)
    PreemptBackend be2(1, 16, 128, false);
    be2.flat_row = adversarial_row();
    Generator gen2(*h.model, be2, nullptr, *h.tok, *h.chat);
    gen2.prefill({0, 1});
    std::vector<int32_t> plain;
    gen2.generate(4, [&](int32_t t) { return plain.push_back(t), true; }, Sampling{});
    EXPECT(plain.size() == 4 && plain[0] == kNoiseId);

    // argmax_masked NaN handling and all-NaN fallback to first allowed token
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float lg[3] = {nan_v, 1.0f, 5.0f};
    const uint8_t m1[3] = {1, 1, 0}, m2[3] = {1, 0, 0};
    EXPECT(tona::server::argmax_masked(lg, m1, 3) == 1 && tona::server::argmax_masked(lg, m2, 3) == 0);
}

// P1-2: MTP drafts </think> and JSON inside the block cut by think_budget; schema state must roll back cleanly.
void test_think_budget_cut_rolls_back_schema(Harness& h) {
    const auto cs = compile_json_schema(simple_bool_schema());
    PreemptBackend be(1, 16, 128, true);
    std::vector<float> row(16, 0.0f);
    row[kNoiseId] = 50.0f;
    row[kThinkEndId] = 40.0f;
    row[2] = 5.0f;
    be.flat_row = std::move(row);
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    gen.prefill({0, 1});
    Sampling smp;
    smp.temperature = 0.0f, smp.start_in_think = true, smp.think_budget = 1, smp.schema = cs;
    std::vector<int32_t> out;
    const auto why = gen.generate(40, [&](int32_t t) { return out.push_back(t), true; }, smp);
    EXPECT(why == tona::server::Stop::eos);
    const std::string full = decode_tokens(*h.tok, out);
    const size_t pos = full.find("</think>");
    EXPECT(pos != std::string::npos);
    const json parsed = json::parse(full.substr(pos + 8));
    EXPECT(parsed.is_object() && parsed.at("ok").get<bool>());
}

}  // namespace

int main() {
    return tona::test::run("test_json_schema_gen", [] {
        Harness h;
        test_greedy_and_sampled_with_and_without_mtp(h);
        test_thinking_mode_and_forced_budget_close(h);
        test_assistant_prefill_and_unconstrained_unchanged(h);
        test_think_budget_cut_rolls_back_schema(h);
    });
}
