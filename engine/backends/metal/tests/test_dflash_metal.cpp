// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// GPU-vs-CPU oracle cross-check for Metal DFlash + LiLiCorr on Nemotron-H (Bolt):
// - Default (no args): builds a synthetic Bolt (d=256, hd=128, ssm_state=128) + LiLiCorr (SWA=16, block_size=8,
//   lc_hidden=128, topk=8) and checks DFlash backbone (anchor, hidden, logits) vs ref::DFlash after decode, prefill
//   and SWA wrap-around, GPU LiLiCorr vs ref::LiLiCorr, and save/load/stash/unstash bit-identity.
// - With args: test_dflash_metal MODEL.gguf DRAFTER.gguf [--oracle] checks real Bolt + official LiLiCorr GGUF.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "backends/metal/metal.h"
#include "core/registry.h"
#include "models/model_registry.h"
#include "models/nemotron_h/dflash.h"
#include "models/nemotron_h/nemotron_h_moe.h"
#include "models/ref/ref.h"
#include "testing/lilicorr_fixture.h"
#include "testing/test_support.h"

using namespace tona::test::lc;

namespace {

constexpr uint64_t MD = 256, MVOCAB = 128, MLAT = 64, MFF = 64, MSHEXP = 64;

std::string write_metal_bolt(const tona::test::TempDir& dir, const std::string& file) {
    Spec s{{"token_embd.weight", {MD, MVOCAB}},
           {"output_norm.weight", {MD}},
           {"output.weight", {MD, MVOCAB}},
           {"blk.0.attn_norm.weight", {MD}},
           {"blk.0.ffn_gate_inp.weight", {MD, 4}},
           {"blk.0.exp_probs_b.bias", {4}},
           {"blk.0.ffn_up_exps.weight", {MLAT, MFF, 4}},
           {"blk.0.ffn_down_exps.weight", {MFF, MLAT, 4}},
           {"blk.0.ffn_latent_down.weight", {MD, MLAT}},
           {"blk.0.ffn_latent_up.weight", {MLAT, MD}},
           {"blk.0.ffn_up_shexp.weight", {MD, MSHEXP}},
           {"blk.0.ffn_down_shexp.weight", {MSHEXP, MD}},
           {"blk.1.attn_norm.weight", {MD}},
           {"blk.1.attn_q.weight", {MD, MD}},
           {"blk.1.attn_k.weight", {MD, 128}},
           {"blk.1.attn_v.weight", {MD, 128}},
           {"blk.1.attn_output.weight", {MD, MD}}};
    std::vector<std::string> toks;
    std::vector<int32_t> ttypes(MVOCAB, 1);
    toks.reserve(MVOCAB);
    for (uint64_t i = 0; i < MVOCAB; i++) toks.push_back("t" + std::to_string(i));
    toks[11] = "<|im_end|>", ttypes[11] = 3;

    tona::test::GgufWriter w;
    w.header(s.size(), 34);
    w.kv_str("general.architecture", "nemotron_h_moe");
    w.kv_u32("nemotron_h_moe.block_count", 2);
    w.kv_u32("nemotron_h_moe.context_length", 128);
    w.kv_u32("nemotron_h_moe.embedding_length", MD);
    w.kv_arr_i32("nemotron_h_moe.feed_forward_length", {MFF, 0});
    w.kv_u32("nemotron_h_moe.attention.head_count", 2);
    w.kv_arr_i32("nemotron_h_moe.attention.head_count_kv", {0, 1});
    w.kv_f32("nemotron_h_moe.attention.layer_norm_rms_epsilon", 1e-5f);
    w.kv_u32("nemotron_h_moe.attention.key_length", 128);
    w.kv_u32("nemotron_h_moe.attention.value_length", 128);
    w.kv_u32("nemotron_h_moe.expert_count", 4);
    w.kv_u32("nemotron_h_moe.expert_group_count", 1);
    w.kv_u32("nemotron_h_moe.expert_gating_func", 2);
    w.kv_u32("nemotron_h_moe.vocab_size", MVOCAB);
    w.kv_u32("nemotron_h_moe.ssm.conv_kernel", 4);
    w.kv_u32("nemotron_h_moe.ssm.state_size", 128);
    w.kv_u32("nemotron_h_moe.ssm.group_count", 1);
    w.kv_u32("nemotron_h_moe.ssm.inner_size", 256);
    w.kv_u32("nemotron_h_moe.ssm.time_step_rank", 2);
    w.kv_arr_i32("nemotron_h_moe.expert_feed_forward_length", {MFF, 0});
    w.kv_arr_i32("nemotron_h_moe.expert_used_count", {2, 0});
    w.kv_u32("nemotron_h_moe.expert_shared_feed_forward_length", MSHEXP);
    w.kv_u32("nemotron_h_moe.expert_shared_count", 1);
    w.kv_bool("nemotron_h_moe.expert_weights_norm", true);
    w.kv_f32("nemotron_h_moe.expert_weights_scale", 5.0f);
    w.kv_u32("nemotron_h_moe.moe_latent_size", MLAT);
    w.kv_u32("general.quantization_version", 2);
    w.kv_str("tokenizer.ggml.model", "gpt2");
    w.kv_str("tokenizer.ggml.pre", "pixtral");
    w.kv_arr_str("tokenizer.ggml.tokens", toks);
    w.kv_arr_i32("tokenizer.ggml.token_type", ttypes);
    w.kv_arr_str("tokenizer.ggml.merges", {});
    w.kv_u32("tokenizer.ggml.eos_token_id", 11);
    w.kv_u32("tokenizer.ggml.bos_token_id", 1);
    write_tensors(w, s, {}, 3003);
    const std::string path = (dir.path() / file).string();
    w.save(path);
    return path;
}

double max_rel_diff(const float* a, const float* b, size_t n) {
    double md = 0.0, mr = 0.0;
    for (size_t i = 0; i < n; i++) {
        md = std::max(md, (double)std::fabs(a[i] - b[i]));
        mr = std::max(mr, (double)std::fabs(b[i]));
    }
    return md / std::max(mr, 1e-12);
}

std::vector<float> make_block_emb(const tona::ref::DFlash& dfl, int32_t last, int64_t d) {
    const int nb = dfl.block_size();
    std::vector<float> emb((size_t)nb * (size_t)d);
    dfl.embed(last, emb.data());
    for (int i = 1; i < nb; i++) dfl.embed(dfl.mask_token(), emb.data() + (size_t)i * (size_t)d);
    return emb;
}

// Feeds token sequence through CPU oracle + ref::DFlash; returns features of each target layer at each step
void feed_oracle(tona::ref::Oracle& orc, tona::ref::DFlash& dfl, const tona::ModelBase& base,
                 const std::vector<int32_t>& seq) {
    const int64_t d = (int64_t)base.dims().d_model;
    const auto& tl = dfl.target_layers();
    std::vector<float> feat(tl.size() * (size_t)d);
    for (size_t i = 0; i < seq.size(); i++) {
        tona::ref::Trace tr;
        orc.step(seq[i], &tr);
        for (size_t fi = 0; fi < tl.size(); fi++) {
            if (tl[fi] == 0) {
                dfl.embed(seq[i], feat.data() + fi * (size_t)d);
            } else {
                const auto& prev = tr.residual[(size_t)(tl[fi] - 1)];
                std::copy(prev.begin(), prev.end(), feat.begin() + (std::ptrdiff_t)(fi * (size_t)d));
            }
        }
        dfl.inject(feat.data(), (int64_t)i);
    }
}

void check_scorer_vs_cpu(const tona::backend::Backend& be, const tona::ref::DFlash& dfl, const char* label) {
    std::vector<float> cpu_probs;
    const auto cpu_toks = dfl.select_lilicorr(be.draft_logits(), be.draft_hidden(), be.draft_anchor(), &cpu_probs);
    std::vector<int32_t> gpu_tok_v;
    std::vector<float> gpu_prob_v;
    EXPECT(be.draft_lilicorr_result(gpu_tok_v, gpu_prob_v));
    if (gpu_tok_v.empty()) return;
    const int32_t* gpu_toks = gpu_tok_v.data();
    const float* gpu_probs = gpu_prob_v.data();
    int match = 0;
    double max_dp = 0.0;
    for (size_t i = 0; i < cpu_toks.size(); i++) {
        match += (gpu_toks[i] == cpu_toks[i]);
        max_dp = std::max(max_dp, (double)std::fabs(gpu_probs[i] - cpu_probs[i]));
    }
    std::fprintf(stderr, "  [%s] GPU vs CPU LiLiCorr: %d/%zu tokens identical, max |dp| %.2e\n", label, match,
                 cpu_toks.size(), max_dp);
    EXPECT(match == (int)cpu_toks.size() && max_dp < 1e-3);
}

void test_synthetic_metal() {
    const tona::test::TempDir dir("dflash_metal");
    const std::string bolt_path = write_metal_bolt(dir, "mbolt.gguf");
    DraftCfg c;
    c.d = MD, c.vocab = MVOCAB, c.n_layer = 2, c.n_head = 2, c.n_kv = 1, c.hd = 128, c.ff = 256, c.group = 16;
    c.block_size = 8, c.swa = 16, c.mask_id = 5, c.target_layers = {0, 1};
    c.lc_hidden = 128, c.lc_topk = 8, c.lc_heads = 1, c.lc_layers = 2, c.lc_factor = 128, c.lc_mlp = 256;
    const std::string lc_path = write_draft(dir, "mlc.gguf", c);

    const auto base = tona::load_model(bolt_path);
    const tona::Gguf dg(lc_path);
    tona::ref::DFlash dfl(dg, *base);
    auto orc = tona::ref::make_oracle(*base);

    tona::backend::CreateOptions co;
    co.max_ctx = 128, co.drafter = &dg, co.feat_layers = dfl.target_layers();
    auto be = tona::backend::registry::create("metal", *base, co);

    // 22 tokens (> SWA 16 to exercise ring wrap-around): first 18 via prefill, last 4 via decode
    std::vector<int32_t> seq(22);
    for (size_t i = 0; i < seq.size(); i++) seq[i] = (int32_t)((i * 7 + 3) % MVOCAB);
    feed_oracle(*orc, dfl, *base, seq);
    be->prefill(seq.data(), 18, nullptr);
    for (size_t i = 18; i < seq.size(); i++) {
        be->forward(&seq[i], 1);
        be->commit(1);
        be->draft(1, nullptr, 0);
    }

    const int32_t last = 17;
    const std::vector<float> emb = make_block_emb(dfl, last, (int64_t)MD);
    be->draft(0, emb.data(), dfl.block_size());

    const double anc_rel = max_rel_diff(be->draft_anchor(), dfl.anchor_context(21), MD);
    std::fprintf(stderr, "  [synthetic] anchor rel diff: %.2e\n", anc_rel);
    EXPECT(anc_rel < 1e-4);

    const auto cpu_e2e = dfl.draft(last, 22, dfl.block_size());
    check_scorer_vs_cpu(*be, dfl, "synthetic");
    std::vector<int32_t> e2e_tok;
    std::vector<float> e2e_prob;
    EXPECT(be->draft_lilicorr_result(e2e_tok, e2e_prob));
    int e2e_match = 0;
    for (size_t i = 0; i < cpu_e2e.size() && i < e2e_tok.size(); i++) e2e_match += (e2e_tok[i] == cpu_e2e[i]);
    std::fprintf(stderr, "  [synthetic] GPU e2e vs ref::DFlash::draft: %d/%zu tokens equal\n", e2e_match,
                 cpu_e2e.size());
    EXPECT(e2e_match == (int)cpu_e2e.size());

    // Save -> advance -> load -> stash -> reset -> unstash: draft outputs must stay bit-identical
    const size_t n_lg = (size_t)(dfl.block_size() - 1) * MVOCAB;
    std::vector<float> lg0(be->draft_logits(), be->draft_logits() + n_lg);
    std::vector<int32_t> tk0 = e2e_tok;
    be->save_state();
    int32_t extra = 23;
    be->forward(&extra, 1);
    be->commit(1);
    be->draft(1, nullptr, 0);
    be->load_state();
    tona::backend::HostSnap snap;
    be->stash(snap);
    (*be).reset();
    be->unstash(snap);
    be->draft(0, emb.data(), dfl.block_size());
    EXPECT(std::memcmp(lg0.data(), be->draft_logits(), n_lg * sizeof(float)) == 0);
    std::vector<int32_t> tk1;
    std::vector<float> pr1;
    EXPECT(be->draft_lilicorr_result(tk1, pr1));
    EXPECT(tk1 == tk0);
}

void test_real_metal(const std::string& model_path, const std::string& draft_path, bool run_oracle) {
    const auto base = tona::load_model(model_path);
    const tona::Gguf dg(draft_path);
    tona::ref::DFlash dfl(dg, *base);
    tona::backend::CreateOptions co;
    co.max_ctx = 4096, co.drafter = &dg, co.feat_layers = dfl.target_layers();
    auto be = tona::backend::registry::create("metal", *base, co);

    const std::vector<int32_t> seq = {1, 200, 345, 512, 777, 1024, 2048, 4096};
    be->prefill(seq.data(), 6, nullptr);
    for (size_t i = 6; i < seq.size(); i++) {
        be->forward(&seq[i], 1);
        be->commit(1);
        be->draft(1, nullptr, 0);
    }
    const int32_t last = 8192;
    const std::vector<float> emb = make_block_emb(dfl, last, (int64_t)base->dims().d_model);
    // Warmup + timed draft call
    be->draft(0, emb.data(), dfl.block_size());
    const auto t0 = std::chrono::steady_clock::now();
    be->draft(0, emb.data(), dfl.block_size());
    const double gpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const auto tc0 = std::chrono::steady_clock::now();
    check_scorer_vs_cpu(*be, dfl, "real");
    const double cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
    std::fprintf(stderr, "  [real] Metal DFlash+LiLiCorr: %.2f ms (CPU scorer alone: %.2f ms)\n", gpu_ms, cpu_ms);

    if (run_oracle) {
        auto orc = tona::ref::make_oracle(*base);
        feed_oracle(*orc, dfl, *base, seq);
        const double anc_rel =
            max_rel_diff(be->draft_anchor(), dfl.anchor_context((int64_t)seq.size() - 1), base->dims().d_model);
        const auto ref_toks = dfl.draft(last, (int64_t)seq.size(), dfl.block_size());
        std::vector<int32_t> gpu_tok;
        std::vector<float> gpu_prob;
        EXPECT(be->draft_lilicorr_result(gpu_tok, gpu_prob));
        int match = 0;
        for (size_t i = 0; i < ref_toks.size() && i < gpu_tok.size(); i++) match += (gpu_tok[i] == ref_toks[i]);
        std::fprintf(stderr, "  [real oracle] anchor rel diff %.2e, e2e tokens %d/%zu equal\n", anc_rel, match,
                     ref_toks.size());
        EXPECT(anc_rel < 1e-3 && match == (int)ref_toks.size());
    }
}

}  // namespace

int main(int argc, char** argv) {
    tona::metal::register_backend();
    return tona::test::run("dflash_metal", [&] {
        if (argc >= 3) {
            const bool orc = argc >= 4 && std::string(argv[3]) == "--oracle";
            test_real_metal(argv[1], argv[2], orc);
        } else {
            test_synthetic_metal();
        }
    });
}
