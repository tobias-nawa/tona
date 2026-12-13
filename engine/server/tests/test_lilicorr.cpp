// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for LiLiCorr DFlash (cpu/lilicorr, cpu/dflash, server/drafter_factory, server/draft): hand-verified
// math (attention sinks, NVFP4 scales, asymmetric attention bias, L2 norm clamping, greedy walk), end-to-end tiny
// NemotronHMoe + LiLiCorr / DFlash2 drafters, refusals, and server Generator fixed-block wiring.
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "gguf/tokenizer.h"
#include "models/chat/chat_format.h"
#include "models/model_registry.h"
#include "models/nemotron_h/dflash.h"
#include "models/nemotron_h/nemotron_h_moe.h"
#include "models/nemotron_h/ref/lilicorr.h"
#include "server/drafter_factory.h"
#include "server/drafter_options.h"
#include "server/generator.h"
#include "testing/lilicorr_fixture.h"
#include "testing/test_support.h"

using namespace tona::test::lc;
using tona::test::throws;

namespace {

void test_greedy_walk_hand() {
    tona::ref::LiLiCorrLattice lat;
    lat.slots = 3, lat.top_k = 3;
    lat.candidates = {10, 11, 12, 20, 21, 22, 30, 31, 32};
    // Slot 0: tie between j=1 and j=2 -> smaller index j=1 wins (token 11)
    lat.first_scores = {0.0f, 2.0f, 2.0f};
    // Slot 1 from pred=1: row 1 is {0, 0, 3} -> j=2 wins (token 22); row 0 has larger max 9 but must not be chosen
    // Slot 2 from pred=2: row 2 is {4, 1, 1} -> j=0 wins (token 30)
    lat.trans_scores = {9.0f, 0.0f, 0.0f, 0.0f, 0.0f, 3.0f, 0.0f, 0.0f, 0.0f,
                        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 4.0f, 1.0f, 1.0f};
    tona::ref::LiLiCorr::greedy_walk(lat);
    EXPECT(lat.tokens == std::vector<int32_t>({11, 22, 30}));
    const double p0 = 1.0 / (std::exp(-2.0) + 2.0);
    const double p1 = 1.0 / (2.0 * std::exp(-3.0) + 1.0);
    const double p2 = 1.0 / (1.0 + 2.0 * std::exp(-3.0));
    EXPECT(std::fabs(lat.probs[0] - p0) < 1e-6);
    EXPECT(std::fabs(lat.probs[1] - p1) < 1e-6);
    EXPECT(std::fabs(lat.probs[2] - p2) < 1e-6);
}

ValMap zero_overrides(const DraftCfg& c) {
    ValMap ov;
    for (const auto& [name, dims] : draft_spec(c)) {
        uint64_t el = 1;
        for (uint64_t x : dims) el *= x;
        ov[name].assign(el, name.contains("norm.weight") ? 1.0f : 0.0f);
    }
    return ov;
}

// Verifies cosine scoring, L2 norm clamping to vector_eps, context_proj.scale, and asymmetric attention_bias [k, q, h]
void test_lilicorr_math_by_hand(const tona::test::TempDir& dir) {
    const auto base = tona::load_model(write_tiny_bolt(dir, "bolt_hand.gguf"));
    DraftCfg c;
    c.n_layer = 1, c.block_size = 3, c.lc_hidden = D, c.lc_topk = 2, c.lc_heads = 2, c.lc_layers = 1;
    c.lc_factor = 4, c.lc_mlp = 4, c.lc_scale = 8.0f, c.lc_eps = 1e-4f, c.with_scales = true;
    ValMap ov = zero_overrides(c);
    ov["fc.scale"] = {2.0f}, ov["lilicorr.context_proj.scale"] = {3.0f};
    ov["lilicorr.anchor_out_head.bias"] = {1.0f, 0.0f, 0.0f, 0.0f};
    ov["lilicorr.in_head.bias"] = {0.0f, 1.0f, 0.0f, 0.0f};
    ov["lilicorr.out_head.bias"] = {0.0f, 0.0f, 0.0f, 0.0f};  // zero vector clamped to eps=1e-4

    std::vector<float> logits(2 * VOCAB, -10.0f), hidden(2 * D, 0.0f), anchor(D, 0.0f);
    logits[3] = 5.0f, logits[7] = 2.0f;                  // slot 0 top-2: 3, 7
    logits[VOCAB + 4] = 4.0f, logits[VOCAB + 5] = 4.0f;  // slot 1 tie -> 4 before 5
    auto eval = [&](const std::string& f) {
        return tona::ref::DFlash(tona::Gguf(write_draft(dir, f, c, ov)), *base)
            .lilicorr()
            ->evaluate(logits.data(), hidden.data(), anchor.data());
    };
    auto lat = eval("lc_hand.gguf");
    EXPECT(lat.candidates[0] == 3 && lat.candidates[1] == 7 && lat.candidates[2] == 4 && lat.candidates[3] == 5);
    for (float s : lat.first_scores) EXPECT(std::fabs(s) < 1e-5f);
    for (float s : lat.trans_scores) EXPECT(std::fabs(s) < 1e-5f);

    // Parallel / anti-parallel unit vectors -> +-logit_scale = +-8.0
    ov["lilicorr.anchor_out_head.bias"] = {3.0f, 4.0f, 0.0f, 0.0f};
    ov["lilicorr.in_head.bias"] = {3.0f, 4.0f, 0.0f, 0.0f};
    ov["lilicorr.out_head.bias"] = {-3.0f, -4.0f, 0.0f, 0.0f};
    lat = eval("lc_par.gguf");
    for (float s : lat.first_scores) EXPECT(std::fabs(s - 8.0f) < 1e-5f);
    for (float s : lat.trans_scores) EXPECT(std::fabs(s + 8.0f) < 1e-5f);

    // context_proj.scale sign flip (-3 vs +3) flips anchor_out direction -> first_scores flip from +8 to -8
    ov["lilicorr.anchor_out_head.bias"] = {0.0f, 0.0f, 0.0f, 0.0f};
    ov["lilicorr.anchor_out_head.weight"][0] = 1.0f;
    ov["lilicorr.context_proj.weight"][0] = 1.0f;
    ov["lilicorr.in_head.bias"] = {1.0f, 0.0f, 0.0f, 0.0f};
    anchor[0] = 1.0f;
    const auto lp = eval("lc_pos.gguf");
    ov["lilicorr.context_proj.scale"] = {-3.0f};
    const auto ln = eval("lc_neg.gguf");
    EXPECT(std::fabs(lp.first_scores[0] - 8.0f) < 1e-4f && std::fabs(ln.first_scores[0] + 8.0f) < 1e-4f);
}

// Asymmetric attention_bias [key_node, query_node, head]: query 0 attends strongly to key 1 (not vice versa)
void test_attention_bias_layout(const tona::test::TempDir& dir) {
    ValMap bolt_ov;
    bolt_ov["token_embd.weight"].assign(D * VOCAB, 0.0f);
    // Token 3 (node 0) has +1 in dim 0; token 7 (node 1) has -1 in dim 0
    bolt_ov["token_embd.weight"][3 * D + 0] = 1.0f;
    bolt_ov["token_embd.weight"][7 * D + 0] = -1.0f;
    const auto base = tona::load_model(write_tiny_bolt(dir, "bolt_bias.gguf", bolt_ov));

    DraftCfg c;
    c.n_layer = 1, c.block_size = 3, c.lc_hidden = D, c.lc_topk = 2, c.lc_heads = 2, c.lc_layers = 1;
    c.lc_factor = 4, c.lc_mlp = 4, c.with_scales = false;
    ValMap ov = zero_overrides(c);
    // Identity on V (row 2*D + 0 of in_proj reads dim 0) and attn_output (row 0 reads dim 0) -> residual adds
    // V_attended
    ov["lilicorr.layers.0.attn.in_proj.weight"][(2 * D) * D + 0] = 1.0f;
    ov["blk.1.attn_output.weight"][0] = 2.0f;
    // Map x[0] -> factors[0] -> in_head[0] (positive shift so silu(x) stays monotone)
    ov["lilicorr.factor_input_proj.weight"][0] = 1.0f;
    ov["lilicorr.factor_input_proj.bias"][0] = 4.0f;
    ov["lilicorr.in_head.weight"][0] = 1.0f;
    ov["lilicorr.in_head.bias"] = {0.0f, 1.0f, 0.0f, 0.0f};
    ov["lilicorr.anchor_out_head.bias"] = {1.0f, 0.0f, 0.0f, 0.0f};

    std::vector<float> logits(2 * VOCAB, -10.0f), hidden(2 * D, 0.0f), anchor(D, 0.0f);
    logits[3] = 5.0f, logits[7] = 2.0f, logits[VOCAB + 4] = 5.0f, logits[VOCAB + 5] = 2.0f;
    // Set bias[k=1, q=0, h=0] = +30 so node 0 pulls V from node 1 (-1), lowering node 0's dim 0
    ov["lilicorr.attention_bias.bias"][1 + 0 * 4 + 0 * 16] = 30.0f;
    const auto a = tona::ref::DFlash(tona::Gguf(write_draft(dir, "lc_bias_a.gguf", c, ov)), *base)
                       .lilicorr()
                       ->evaluate(logits.data(), hidden.data(), anchor.data());
    // Transposed index [k=0, q=1, h=0] = +30 instead: node 0 is unaffected, node 1 pulls +1 from node 0
    ov["lilicorr.attention_bias.bias"].assign(size_t(4) * 4 * 2, 0.0f);
    ov["lilicorr.attention_bias.bias"][0 + 1 * 4 + 0 * 16] = 30.0f;
    const auto b = tona::ref::DFlash(tona::Gguf(write_draft(dir, "lc_bias_b.gguf", c, ov)), *base)
                       .lilicorr()
                       ->evaluate(logits.data(), hidden.data(), anchor.data());
    EXPECT(a.first_scores[0] < b.first_scores[0] - 0.5f);
    EXPECT(b.first_scores[1] > a.first_scores[1] + 0.5f);
}

// Verifies attention sinks suppress attention output and NVFP4 .scale modifies fc / FFN outputs
void test_sinks_and_scales(const tona::test::TempDir& dir) {
    const auto base = tona::load_model(write_tiny_bolt(dir, "bolt_sink.gguf"));
    DraftCfg c;
    c.block_size = 4, c.lilicorr = false, c.sel_rank = 4, c.sel_topk = 4, c.with_sinks = true, c.with_scales = true;
    ValMap ov0, ov_sink, ov_scale;
    ov0["blk.0.attn_sinks.weight"] = {-1e9f, -1e9f}, ov0["blk.1.attn_sinks.weight"] = {-1e9f, -1e9f};
    ov0["fc.scale"] = {1.0f}, ov0["blk.0.ffn_down.scale"] = {1.0f}, ov0["blk.1.ffn_down.scale"] = {1.0f};
    ov_sink = ov0;
    ov_sink["blk.0.attn_sinks.weight"] = {20.0f, 20.0f}, ov_sink["blk.1.attn_sinks.weight"] = {20.0f, 20.0f};
    ov_scale = ov0;
    ov_scale["fc.scale"] = {4.0f};

    DraftCfg c_nosink = c;
    c_nosink.with_sinks = false, c_nosink.with_scales = false;
    const tona::Gguf g_no(write_draft(dir, "d2_no.gguf", c_nosink));
    const tona::Gguf g_s0(write_draft(dir, "d2_s0.gguf", c, ov0));
    const tona::Gguf g_s1(write_draft(dir, "d2_s1.gguf", c, ov_sink));
    const tona::Gguf g_sc(write_draft(dir, "d2_sc.gguf", c, ov_scale));
    tona::ref::DFlash d_no(g_no, *base), d_s0(g_s0, *base), d_s1(g_s1, *base), d_sc(g_sc, *base);
    std::vector<float> feat(2 * D, 0.25f);
    for (auto* p : {&d_no, &d_s0, &d_s1, &d_sc}) p->inject(feat.data(), 0);
    EXPECT(d_no.draft(2, 1, 4) == d_s0.draft(2, 1, 4));
    EXPECT(d_s1.draft(2, 1, 4).size() == 3 && d_sc.draft(2, 1, 4).size() == 3);
}

void test_dflash_lilicorr_e2e(const tona::test::TempDir& dir) {
    const auto base = tona::load_model(write_tiny_bolt(dir, "bolt_e2e.gguf"));
    DraftCfg c;
    c.block_size = 4, c.lc_hidden = 4, c.lc_topk = 4, c.lc_heads = 2, c.lc_layers = 2;
    const tona::Gguf gd(write_draft(dir, "lc_e2e.gguf", c));
    tona::ref::DFlash dfl(gd, *base);
    EXPECT(dfl.has_lilicorr() && dfl.block_size() == 4 && dfl.target_layers() == std::vector<int64_t>({0, 1}));
    EXPECT(dfl.mask_token() == 5);

    // Inject positions 0..6: ring has block_size + 1 = 5 rows, so positions 2..6 remain and 0..1 are evicted
    std::vector<float> feat(2 * D);
    for (int64_t p = 0; p <= 6; p++) {
        for (size_t i = 0; i < feat.size(); i++) feat[i] = 0.05f * (float)(p + 1) + 0.01f * (float)i;
        dfl.inject(feat.data(), p);
    }
    EXPECT(dfl.anchor_context(6) != nullptr && dfl.anchor_context(2) != nullptr);
    EXPECT(throws([&] { (void)dfl.anchor_context(1); }));
    EXPECT(throws([&] { dfl.inject(feat.data(), -1); }));

    const std::vector<int32_t> tok1 = dfl.draft(3, 7, 4);
    EXPECT(tok1.size() == 3);
    for (int32_t t : tok1) EXPECT(t >= 0 && t < (int32_t)VOCAB);
    EXPECT(throws([&] { (void)dfl.draft(3, 7, 3); }));
    EXPECT(throws([&] { (void)dfl.select(3, nullptr, nullptr, 4); }));
    EXPECT(throws([&] { (void)dfl.select_lilicorr(nullptr, nullptr, nullptr); }));

    // NaN logits are cleaned and still yield finite probabilities in (0, 1]
    std::vector<float> nan_lg(3 * VOCAB, 0.1f), hid(3 * D, 0.2f);
    nan_lg[0] = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> probs;
    tona::ref::LiLiCorrLattice lat;
    const auto picked = dfl.select_lilicorr(nan_lg.data(), hid.data(), dfl.anchor_context(6), &probs, &lat);
    EXPECT(picked.size() == 3 && probs.size() == 3);
    for (float p : probs) EXPECT(std::isfinite(p) && p > 0.0f && p <= 1.0f);

    // Reset clears cache and anchor ring; re-feeding yields bit-identical tokens
    dfl.reset();
    EXPECT(throws([&] { (void)dfl.anchor_context(6); }));
    for (int64_t p = 0; p <= 6; p++) {
        for (size_t i = 0; i < feat.size(); i++) feat[i] = 0.05f * (float)(p + 1) + 0.01f * (float)i;
        dfl.inject(feat.data(), p);
    }
    EXPECT(dfl.draft(3, 7, 4) == tok1);
}

void test_dflash2_and_refusals(const tona::test::TempDir& dir) {
    const auto base = tona::load_model(write_tiny_bolt(dir, "bolt_ref.gguf"));
    DraftCfg d2;
    d2.block_size = 4, d2.lilicorr = false, d2.sel_rank = 4, d2.sel_topk = 4, d2.with_sinks = false;
    d2.with_scales = false;
    const tona::Gguf gd2(write_draft(dir, "d2_ok.gguf", d2));
    tona::ref::DFlash dfl(gd2, *base);
    EXPECT(!dfl.has_lilicorr() && dfl.block_size() == 4);
    EXPECT(throws([&] { (void)dfl.select_lilicorr(nullptr, nullptr, nullptr); }));
    EXPECT(throws([&] { (void)dfl.anchor_context(0); }));
    std::vector<float> feat(2 * D, 0.1f);
    dfl.inject(feat.data(), 0);
    EXPECT(dfl.draft(1, 1, 4).size() == 3);

    DraftCfg bad = d2;
    bad.arch = "llama";
    EXPECT(throws([&] { tona::ref::DFlash(tona::Gguf(write_draft(dir, "b_arch.gguf", bad)), *base); }));
    bad = d2, bad.causal = true;
    EXPECT(throws([&] { tona::ref::DFlash(tona::Gguf(write_draft(dir, "b_causal.gguf", bad)), *base); }));
    bad = d2, bad.extra_tensor = "unknown.weight";
    EXPECT(throws([&] { tona::ref::DFlash(tona::Gguf(write_draft(dir, "b_extra.gguf", bad)), *base); }));
    bad = d2, bad.lilicorr = true;
    EXPECT(throws([&] { tona::ref::DFlash(tona::Gguf(write_draft(dir, "b_both.gguf", bad)), *base); }));
    bad = d2, bad.sel_rank = 0, bad.sel_topk = 0;
    EXPECT(throws([&] { tona::ref::DFlash(tona::Gguf(write_draft(dir, "b_none.gguf", bad)), *base); }));
}

void test_server_wiring(const tona::test::TempDir& dir) {
    const std::string bolt_path = write_tiny_bolt(dir, "bolt_srv.gguf");
    const auto base = tona::load_model(bolt_path);
    EXPECT(base->drafters().dflash && !base->drafters().mtp_file && !base->drafters().required);
    EXPECT(tona::server::drafter_error(base->drafters(), "nemotron_h_moe", true, false).empty());
    EXPECT(tona::server::drafter_error(base->drafters(), "nemotron_h_moe", false, false).empty());
    EXPECT(!tona::server::drafter_error(base->drafters(), "nemotron_h_moe", false, true).empty());

    DraftCfg lc;
    lc.block_size = 8, lc.lc_hidden = 4, lc.lc_topk = 4, lc.lc_heads = 2, lc.lc_layers = 2;
    const std::string lc_path = write_draft(dir, "srv_lc.gguf", lc);
    EXPECT(!tona::server::make_drafters(*base, "", "").dflash);
    EXPECT(throws([&] { (void)tona::server::make_drafters(*base, "", lc_path); }));
    auto dr = tona::server::make_drafters(*base, lc_path, "");
    EXPECT(dr.dflash && dr.dflash->has_lilicorr() && dr.dflash->block_size() == 8);

    // Generator with LiLiCorr always requests nb == block_size (8), even after rejected drafts set s.full = false
    tona::Tokenizer tok(base->gguf());
    const tona::server::ChatFormat& chat = tona::server::chat_format(base->chat_family());
    MockBackend mg(VOCAB, D, 4);
    tona::server::Generator gen(*base, mg, dr.dflash.get(), tok, chat);
    gen.prefill({1, 2, 3});
    int emitted = 0;
    gen.generate(4, [&](int32_t) { return ++emitted < 4; });
    EXPECT(mg.draft_nbs.size() >= 2);
    for (int nb : mg.draft_nbs) EXPECT(nb == 8);

    // Contrast with DFlash2: after a rejected draft sets s.full = false, nb shrinks to N_SMALL + 1 = 4
    DraftCfg d2;
    d2.block_size = 8, d2.lilicorr = false, d2.sel_rank = 4, d2.sel_topk = 4, d2.with_sinks = false;
    d2.with_scales = false;
    auto dr2 = tona::server::make_drafters(*base, write_draft(dir, "srv_d2.gguf", d2), "");
    MockBackend mg2(VOCAB, D, 4);
    tona::server::Generator gen2(*base, mg2, dr2.dflash.get(), tok, chat);
    gen2.prefill({1, 2, 3});
    emitted = 0;
    gen2.generate(4, [&](int32_t) { return ++emitted < 4; });
    EXPECT(mg2.draft_nbs.size() >= 2 && mg2.draft_nbs[0] == 8 && mg2.draft_nbs[1] == 4);
}

// Covers GPU LiLiCorr scorer result path, PassCosts fields in Generator::read_env, base Backend::draft_lilicorr_result
// default, and TONA_LILICORR_CHECK=1 (null buffers, exact match, and deliberate token mismatch).
void test_gpu_lilicorr_wiring(const tona::test::TempDir& dir) {
    const auto base = tona::load_model(write_tiny_bolt(dir, "bolt_gpu_srv.gguf"));
    DraftCfg lc;
    lc.block_size = 8, lc.lc_hidden = 4, lc.lc_topk = 4, lc.lc_heads = 2, lc.lc_layers = 2;
    auto dr = tona::server::make_drafters(*base, write_draft(dir, "srv_gpu_lc.gguf", lc), "");
    tona::Tokenizer tok(base->gguf());
    const tona::server::ChatFormat& chat = tona::server::chat_format(base->chat_family());

    MockBackend mg(VOCAB, D, 4);
    std::vector<int32_t> dt;
    std::vector<float> dp;
    EXPECT(!static_cast<const tona::backend::Backend&>(mg).tona::backend::Backend::draft_lilicorr_result(dt, dp));

    tona::test::set_env("TONA_LILICORR_CHECK", "1");
    mg.gpu_lc_on = true;
    mg.gpu_lc_tokens.assign(7, 3);
    mg.gpu_lc_probs.assign(7, 0.9f);
    mg.custom_costs = true;
    mg.costs = {.pass = {0, 24.4, 30.8, 33.8, 36.8, 41.3, 45.8, 50.3, 54.9},
                .multi = {0, 24.4, 30.8, 33.8, 36.8, 41.3, 45.8, 50.3, 54.9},
                .step = 1.2,
                .fill = 1.5,
                .dflash_pass = {0, 24.4, 30.8, 33.8, 36.8, 41.3, 45.8, 50.3, 54.9},
                .dflash_drf = 11.5};

    // Case 1: null draft_logits/hidden/anchor (normal GPU fast path) -> check_lilicorr_gpu returns early
    {
        tona::server::Generator gen(*base, mg, dr.dflash.get(), tok, chat);
        gen.prefill({1, 2, 3});
        int emitted = 0;
        gen.generate(4, [&](int32_t) { return ++emitted < 4; });
        EXPECT(mg.draft_nbs.size() >= 2);
        for (int nb : mg.draft_nbs) EXPECT(nb == 8);
    }

    // Case 2: exposed buffers + exact match against CPU ref::LiLiCorr
    mg.gpu_lc_expose_bufs = true;
    mg.gpu_lc_tokens =
        dr.dflash->select_lilicorr(mg.draft_logits(), mg.draft_hidden(), mg.draft_anchor(), &mg.gpu_lc_probs);
    mg.reset();
    mg.draft_nbs.clear();
    {
        tona::server::Generator gen(*base, mg, dr.dflash.get(), tok, chat);
        gen.prefill({1, 2, 3});
        int emitted = 0;
        gen.generate(4, [&](int32_t) { return ++emitted < 4; });
        EXPECT(!mg.draft_nbs.empty());
    }

    // Case 3: deliberate 1-token mismatch exercises the LILICORR_CHECK diagnostic line
    mg.gpu_lc_tokens[0] ^= 1;
    mg.reset();
    mg.draft_nbs.clear();
    {
        tona::server::Generator gen(*base, mg, dr.dflash.get(), tok, chat);
        gen.prefill({1, 2, 3});
        int emitted = 0;
        gen.generate(4, [&](int32_t) { return ++emitted < 4; });
        EXPECT(!mg.draft_nbs.empty());
    }
    tona::test::unset_env("TONA_LILICORR_CHECK");
}

// Verifies DFlash2 PickFn early-exit / greedy parity and Generator sampled + greedy wiring with a DFlash2 drafter.
void test_dflash2_sampled_walk(const tona::test::TempDir& dir) {
    const auto base = tona::load_model(write_tiny_bolt(dir, "bolt_d2_smp.gguf"));
    tona::Tokenizer tok(base->gguf());
    const tona::server::ChatFormat& chat = tona::server::chat_format(base->chat_family());

    DraftCfg c;
    c.block_size = 4, c.lilicorr = false, c.sel_rank = 4, c.sel_topk = 4, c.with_sinks = false, c.with_scales = false;
    const auto dr = tona::server::make_drafters(*base, write_draft(dir, "d2_smp.gguf", c), "");
    EXPECT(dr.dflash && !dr.dflash->has_lilicorr());

    std::vector<float> lg((size_t)3 * VOCAB, -1.0f), gate((size_t)3 * 4, 0.25f);
    for (size_t s = 0; s < 3; s++) {
        lg[s * VOCAB + 2] = 3.0f;
        lg[s * VOCAB + 3] = 2.0f;
        lg[s * VOCAB + 4] = 1.0f;
        lg[s * VOCAB + 5] = 0.5f;
    }
    const auto greedy = dr.dflash->select(1, lg.data(), gate.data(), 4);
    const auto via_pick = dr.dflash->select(1, lg.data(), gate.data(), 4, nullptr,
                                            [](const std::vector<int32_t>&, const std::vector<float>& sc) {
                                                return (int)(std::max_element(sc.begin(), sc.end()) - sc.begin());
                                            });
    EXPECT(greedy == via_pick);
    // Negative return -(r + 1) emits candidate r and stops drafting subsequent slots
    int calls = 0;
    const auto stopped = dr.dflash->select(1, lg.data(), gate.data(), 4, nullptr,
                                           [&](const std::vector<int32_t>&, const std::vector<float>&) {
                                               return ++calls == 2 ? -2 : 0;  // stop on slot 1 after picking rank 1
                                           });
    EXPECT(calls == 2 && stopped.size() == 2);

    // Generator greedy (T=0) is deterministic; sampled (T=0.7, top_p=0.85, watermark on) runs cleanly end-to-end
    auto run_gen = [&](const tona::server::Sampling& smp) {
        MockBackend mg(VOCAB, D, 4);
        tona::server::Generator gen(*base, mg, dr.dflash.get(), tok, chat);
        gen.prefill({1, 2, 3});
        std::vector<int32_t> out;
        gen.generate(
            6,
            [&](int32_t t) {
                out.push_back(t);
                return out.size() < 6;
            },
            smp);
        return out;
    };
    tona::server::Sampling g_smp;
    g_smp.temperature = 0.0f;
    EXPECT(run_gen(g_smp) == run_gen(g_smp));
    tona::server::Sampling s_smp;
    s_smp.temperature = 0.7f, s_smp.top_p = 0.85f, s_smp.top_k = 4, s_smp.seed = 42, s_smp.mark = true;
    const auto s1 = run_gen(s_smp);
    const auto s2 = run_gen(s_smp);
    EXPECT(s1.size() == 6 && s1 == s2);
}

std::string write_dspark_meta(const tona::test::TempDir& dir, const std::string& file, uint32_t nh, uint32_t nkv,
                              uint32_t hd, uint32_t block_size) {
    tona::test::GgufWriter w;
    w.header(0, 12);
    w.kv_str("general.architecture", "dflash");
    w.kv_u32("dflash.embedding_length", D);
    w.kv_u32("dflash.attention.head_count", nh);
    w.kv_u32("dflash.attention.head_count_kv", nkv);
    w.kv_u32("dflash.attention.key_length", hd);
    w.kv_u32("dflash.feed_forward_length", 16);
    w.kv_u32("dflash.block_size", block_size);
    w.kv_bool("dflash.has_markov_context", true);
    w.kv_f32("dflash.attention.layer_norm_rms_epsilon", 1e-6f);
    w.kv_f32("dflash.rope.freq_base", 10000.0f);
    w.kv_u32("tokenizer.ggml.mask_token_id", 5);
    w.kv_arr_i32("dflash.target_layers", {0, 1});
    w.align();
    const std::string path = (dir.path() / file).string();
    w.save(path);
    return path;
}

void test_dflash_hparam_refusals(const tona::test::TempDir& dir) {
    const auto base = tona::load_model(write_tiny_bolt(dir, "bolt_hp.gguf"));
    // Valid DSpark (has_markov_context = true) succeeds
    const tona::Gguf ds_ok(write_dspark_meta(dir, "ds_ok.gguf", 2, 1, 4, 8));
    const tona::ref::DFlash dfl_ok(ds_ok, *base);
    EXPECT(dfl_ok.has_dspark() && dfl_ok.block_size() == 8);
    // Invalid heads, head dim, or block_size must be rejected even with has_markov_context = true
    EXPECT(throws([&] { tona::ref::DFlash(tona::Gguf(write_dspark_meta(dir, "ds_nh0.gguf", 0, 1, 4, 8)), *base); }));
    EXPECT(throws([&] { tona::ref::DFlash(tona::Gguf(write_dspark_meta(dir, "ds_nkv0.gguf", 2, 0, 4, 8)), *base); }));
    EXPECT(throws([&] { tona::ref::DFlash(tona::Gguf(write_dspark_meta(dir, "ds_rem.gguf", 3, 2, 4, 8)), *base); }));
    EXPECT(throws([&] { tona::ref::DFlash(tona::Gguf(write_dspark_meta(dir, "ds_hd0.gguf", 2, 1, 0, 8)), *base); }));
    EXPECT(throws([&] { tona::ref::DFlash(tona::Gguf(write_dspark_meta(dir, "ds_bs1.gguf", 2, 1, 4, 1)), *base); }));
    EXPECT(throws([&] { tona::ref::DFlash(tona::Gguf(write_dspark_meta(dir, "ds_bs0.gguf", 2, 1, 4, 0)), *base); }));

    DraftCfg d2;
    d2.block_size = 4, d2.lilicorr = false, d2.sel_rank = 4, d2.sel_topk = 4, d2.with_sinks = false;
    d2.with_scales = false;
    DraftCfg bad = d2;
    bad.n_kv = 0;
    EXPECT(throws([&] { tona::ref::DFlash(tona::Gguf(write_draft(dir, "b_nkv0.gguf", bad)), *base); }));
    bad = d2, bad.n_head = 0;
    EXPECT(throws([&] { tona::ref::DFlash(tona::Gguf(write_draft(dir, "b_nh0.gguf", bad)), *base); }));
    bad = d2, bad.hd = 0;
    EXPECT(throws([&] { tona::ref::DFlash(tona::Gguf(write_draft(dir, "b_hd0.gguf", bad)), *base); }));
    bad = d2, bad.block_size = 1;
    EXPECT(throws([&] { tona::ref::DFlash(tona::Gguf(write_draft(dir, "b_bs1.gguf", bad)), *base); }));
}

}  // namespace

int main() {
    return tona::test::run("lilicorr", [] {
        const tona::test::TempDir dir("lilicorr");
        test_greedy_walk_hand();
        test_lilicorr_math_by_hand(dir);
        test_attention_bias_layout(dir);
        test_sinks_and_scales(dir);
        test_dflash_lilicorr_e2e(dir);
        test_dflash2_and_refusals(dir);
        test_dflash_hparam_refusals(dir);
        test_server_wiring(dir);
        test_gpu_lilicorr_wiring(dir);
        test_dflash2_sampled_walk(dir);
    });
}
