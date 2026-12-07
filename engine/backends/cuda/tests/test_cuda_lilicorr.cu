// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CUDA cross-check of the LiLiCorr scorer (backend/cuda/lilicorr.h) against the CPU reference (cpu/lilicorr.h):
// verifies exact candidate IDs (including ties and NaN cleaning), scaled cosine lattice scores, and greedy-walked
// tokens/probabilities on both F32 and NVFP4-quantized weights. Needs the GPU, no model file.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/models/nemotron_h/lilicorr.h"
#include "models/model_registry.h"
#include "models/nemotron_h/dflash.h"
#include "testing/lilicorr_fixture.h"
#include "testing/test_support.h"

namespace {

using namespace tona::test::lc;

struct RawTensor {
    std::string name;
    Dims dims;
    uint32_t type = 0;
    std::vector<uint8_t> data;
};

void write_raw_tensors(tona::test::GgufWriter& w, const std::vector<RawTensor>& ts) {
    uint64_t off = 0;
    for (const auto& t : ts) {
        w.tensor(t.name, t.dims, t.type, off);
        off += (t.data.size() + 31) / 32 * 32;
    }
    w.align();
    for (const auto& t : ts) {
        const size_t at = w.b.size();
        w.b.resize(at + (t.data.size() + 31) / 32 * 32, 0);
        std::memcpy(w.b.data() + at, t.data.data(), t.data.size());
    }
}

void push_f32(std::vector<RawTensor>& ts, uint64_t& seed, const std::string& name, Dims dims, bool norm = false) {
    uint64_t el = 1;
    for (uint64_t x : dims) el *= x;
    std::vector<float> v((size_t)el);
    for (uint64_t i = 0; i < el; i++) v[(size_t)i] = norm ? 1.0f : 0.05f * std::sin((float)(++seed) * 0.37f);
    std::vector<uint8_t> raw(v.size() * sizeof(float));
    std::memcpy(raw.data(), v.data(), raw.size());
    ts.push_back({name, std::move(dims), 0, std::move(raw)});
}

void push_nvfp4(std::vector<RawTensor>& ts, const std::string& name, uint64_t in_dim, uint64_t out_dim, float sc) {
    const size_t nblk = (size_t)((in_dim / 64) * out_dim);
    std::vector<uint8_t> raw(nblk * 36);
    for (size_t b = 0; b < nblk; b++) {
        uint8_t* p = raw.data() + b * 36;
        for (size_t s = 0; s < 4; s++) p[s] = (uint8_t)(0x30 + ((b + s) & 0x0F));
        for (size_t q = 0; q < 32; q++) p[4 + q] = (uint8_t)((b * 7 + q * 13) & 0xFF);
    }
    ts.push_back({name + ".weight", {in_dim, out_dim}, 40, std::move(raw)});
    std::vector<float> bv((size_t)out_dim, 0.02f);
    std::vector<uint8_t> braw(bv.size() * sizeof(float));
    std::memcpy(braw.data(), bv.data(), braw.size());
    ts.push_back({name + ".bias", {out_dim}, 0, std::move(braw)});
    std::vector<uint8_t> sraw(sizeof(float));
    std::memcpy(sraw.data(), &sc, sizeof(float));
    ts.push_back({name + ".scale", {1}, 0, std::move(sraw)});
}

void compare_lattices(const tona::ref::LiLiCorrLattice& gpu, const tona::ref::LiLiCorrLattice& cpu, float tol) {
    EXPECT(gpu.slots == cpu.slots && gpu.top_k == cpu.top_k);
    EXPECT(gpu.candidates == cpu.candidates);
    EXPECT(gpu.tokens == cpu.tokens);
    EXPECT(gpu.first_scores.size() == cpu.first_scores.size());
    EXPECT(gpu.trans_scores.size() == cpu.trans_scores.size());
    EXPECT(gpu.probs.size() == cpu.probs.size());
    for (size_t i = 0; i < gpu.first_scores.size(); i++)
        EXPECT(std::fabs(gpu.first_scores[i] - cpu.first_scores[i]) < tol);
    for (size_t i = 0; i < gpu.trans_scores.size(); i++)
        EXPECT(std::fabs(gpu.trans_scores[i] - cpu.trans_scores[i]) < tol);
    for (size_t i = 0; i < gpu.probs.size(); i++) EXPECT(std::fabs(gpu.probs[i] - cpu.probs[i]) < tol);
}

float* upload_dev_vec(const std::vector<float>& v) {
    float* p = nullptr;
    tona::cuda::cuda_check(cudaMalloc(&p, v.size() * sizeof(float)), "malloc");
    tona::cuda::cuda_check(cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
    return p;
}

void run_case(const tona::ModelBase& base, const tona::Gguf& gd, const std::vector<float>& logits,
              const std::vector<float>& hidden, const std::vector<float>& anchor, float tol) {
    tona::ref::DFlash cpu_dfl(gd, base);
    const auto cpu_lat = cpu_dfl.lilicorr()->evaluate(logits.data(), hidden.data(), anchor.data());

    const auto& emb = *base.embedding_table();
    uint8_t* d_emb = nullptr;
    tona::cuda::cuda_check(cudaMalloc(&d_emb, emb.bytes), "malloc emb");
    tona::cuda::cuda_check(cudaMemcpy(d_emb, emb.data, emb.bytes, cudaMemcpyHostToDevice), "copy emb");
    const tona::cuda::LcEmbed le{d_emb, emb.type, (int64_t)(emb.bytes / emb.dims[1]), (int64_t)base.dims().vocab};
    tona::cuda::LilicorrCuda lc(gd, le);
    EXPECT(lc.bytes() > 0);
    float* d_lg = upload_dev_vec(logits);
    float* d_hid = upload_dev_vec(hidden);
    float* d_anc = upload_dev_vec(anchor);
    lc.enqueue(d_lg, d_hid, d_anc, nullptr);
    tona::cuda::cuda_check(cudaDeviceSynchronize(), "sync");
    tona::ref::LiLiCorrLattice gpu_lat;
    lc.fetch(gpu_lat);
    cudaFree(d_lg), cudaFree(d_hid), cudaFree(d_anc), cudaFree(d_emb);
    compare_lattices(gpu_lat, cpu_lat, tol);
}

void test_f32_and_nan(const tona::test::TempDir& dir) {
    const auto base = tona::load_model(write_tiny_bolt(dir, "bolt_cuda_lc.gguf"));
    DraftCfg c;
    c.block_size = 8, c.lc_hidden = 4, c.lc_topk = 4, c.lc_heads = 2, c.lc_layers = 2;
    const tona::Gguf gd(write_draft(dir, "lc_cuda_f32.gguf", c));

    const int64_t S = c.block_size - 1;
    std::vector<float> logits((size_t)(S * VOCAB)), hidden((size_t)(S * D)), anchor(D);
    for (size_t i = 0; i < logits.size(); i++) logits[i] = 0.3f * std::sin((float)(i + 1) * 0.7f);
    logits[2] = 5.0f, logits[5] = 5.0f;  // exact tie -> smaller token ID wins
    logits[VOCAB + 1] = std::numeric_limits<float>::quiet_NaN();
    for (size_t i = 0; i < hidden.size(); i++) hidden[i] = 0.1f * std::cos((float)(i + 3));
    for (size_t i = 0; i < anchor.size(); i++) anchor[i] = 0.2f * std::sin((float)(i + 5));

    run_case(*base, gd, logits, hidden, anchor, 1e-4f);
}

std::string write_nvfp4_draft(const tona::test::TempDir& dir) {
    constexpr uint64_t kD = 64, kH = 64, kS = 7, kK = 8, kN = kS * kK, kHeads = 4, kMlp = 64, kF = 64;
    std::vector<RawTensor> ts;
    uint64_t seed = 17;
    push_f32(ts, seed, "fc.weight", {2 * kD, kD});
    push_f32(ts, seed, "enc.output_norm.weight", {kD}, true);
    push_f32(ts, seed, "output_norm.weight", {kD}, true);
    push_f32(ts, seed, "blk.0.attn_norm.weight", {kD}, true);
    push_f32(ts, seed, "blk.0.attn_q.weight", {kD, kD});
    push_f32(ts, seed, "blk.0.attn_k.weight", {kD, 32});
    push_f32(ts, seed, "blk.0.attn_v.weight", {kD, 32});
    push_f32(ts, seed, "blk.0.attn_output.weight", {kD, kD});
    push_f32(ts, seed, "blk.0.attn_q_norm.weight", {32}, true);
    push_f32(ts, seed, "blk.0.attn_k_norm.weight", {32}, true);
    push_f32(ts, seed, "blk.0.ffn_norm.weight", {kD}, true);
    push_f32(ts, seed, "blk.0.ffn_gate.weight", {kD, 64});
    push_f32(ts, seed, "blk.0.ffn_up.weight", {kD, 64});
    push_f32(ts, seed, "blk.0.ffn_down.weight", {64, kD});
    push_f32(ts, seed, "blk.0.attn_conv_base", {kD, 2, 2});
    push_f32(ts, seed, "blk.0.attn_conv_proj.weight", {kD, 32});
    push_f32(ts, seed, "blk.0.ffn_conv_base", {kD, 2, 2});
    push_f32(ts, seed, "blk.0.ffn_conv_proj.weight", {kD, 32});
    push_nvfp4(ts, "lilicorr.pass_hidden_proj", kD, kH, 0.25f);
    push_nvfp4(ts, "lilicorr.context_proj", kD, kH, -0.5f);
    push_f32(ts, seed, "blk.2.ffn_norm.weight", {5}, true);
    push_f32(ts, seed, "blk.2.ffn_norm.bias", {5});
    push_f32(ts, seed, "blk.2.ffn_up.weight", {5, kH});
    push_f32(ts, seed, "blk.2.ffn_up.bias", {kH});
    push_f32(ts, seed, "blk.2.ffn_down.weight", {kH, kH});
    push_f32(ts, seed, "blk.2.ffn_down.bias", {kH});
    push_f32(ts, seed, "lilicorr.slot_embedding.weight", {kH, kS});
    push_f32(ts, seed, "lilicorr.rank_embedding.weight", {kH, kK});
    push_f32(ts, seed, "lilicorr.attention_bias.bias", {kN, kN, kHeads});
    push_f32(ts, seed, "blk.1.attn_norm.weight", {kH}, true);
    push_f32(ts, seed, "blk.1.ffn_norm.weight", {kH}, true);
    push_f32(ts, seed, "lilicorr.layers.0.attn.in_proj.weight", {kH, 3 * kH});
    push_f32(ts, seed, "lilicorr.layers.0.attn.in_proj.bias", {3 * kH});
    push_nvfp4(ts, "blk.1.attn_output", kH, kH, 0.75f);
    push_nvfp4(ts, "blk.1.ffn_up", kH, kMlp, 0.5f);
    push_nvfp4(ts, "blk.1.ffn_down", kMlp, kH, 0.5f);
    push_f32(ts, seed, "lilicorr.output_norm.weight", {kH}, true);
    push_f32(ts, seed, "lilicorr.anchor_norm.weight", {kH}, true);
    push_f32(ts, seed, "lilicorr.factor_input_proj.weight", {3 * kH, kH});
    push_f32(ts, seed, "lilicorr.factor_input_proj.bias", {kH});
    push_f32(ts, seed, "lilicorr.out_head.weight", {kH, kF});
    push_f32(ts, seed, "lilicorr.out_head.bias", {kF});
    push_f32(ts, seed, "lilicorr.in_head.weight", {kH, kF});
    push_f32(ts, seed, "lilicorr.in_head.bias", {kF});
    push_f32(ts, seed, "lilicorr.anchor_out_head.weight", {kH, kF});
    push_f32(ts, seed, "lilicorr.anchor_out_head.bias", {kF});

    tona::test::GgufWriter w;
    w.header(ts.size(), 22);
    w.kv_str("general.architecture", "dflash");
    w.kv_u32("dflash.block_count", 1);
    w.kv_u32("dflash.embedding_length", (uint32_t)kD);
    w.kv_u32("dflash.feed_forward_length", 64);
    w.kv_u32("dflash.attention.head_count", 2);
    w.kv_u32("dflash.attention.head_count_kv", 1);
    w.kv_u32("dflash.attention.key_length", 32);
    w.kv_u32("dflash.conv_kernel_size", 2);
    w.kv_u32("dflash.conv_group_size", 8);
    w.kv_u32("dflash.block_size", (uint32_t)(kS + 1));
    w.kv_f32("dflash.attention.layer_norm_rms_epsilon", 1e-6f);
    w.kv_f32("dflash.rope.freq_base", 10000.0f);
    w.kv_u32("tokenizer.ggml.mask_token_id", 5);
    w.kv_arr_i32("dflash.target_layers", {0, 1});
    w.kv_u32("lilicorr.hidden_size", (uint32_t)kH);
    w.kv_u32("lilicorr.candidate_topk", (uint32_t)kK);
    w.kv_u32("lilicorr.num_heads", (uint32_t)kHeads);
    w.kv_u32("lilicorr.num_layers", 1);
    w.kv_u32("lilicorr.factor_dim", (uint32_t)kF);
    w.kv_u32("lilicorr.mlp_hidden_size", (uint32_t)kMlp);
    w.kv_f32("lilicorr.vector_eps", 1e-4f);
    w.kv_f32("lilicorr.logit_scale", 8.0f);
    write_raw_tensors(w, ts);
    const std::string path = (dir.path() / "lc_cuda_nvfp4.gguf").string();
    w.save(path);
    return path;
}

std::string write_bolt64(const tona::test::TempDir& dir) {
    constexpr uint64_t kD = 64, kV = 32, kLat = 16, kSh = 16;
    const Spec s{{"token_embd.weight", {kD, kV}},
                 {"output_norm.weight", {kD}},
                 {"output.weight", {kD, kV}},
                 {"blk.0.attn_norm.weight", {kD}},
                 {"blk.0.ffn_gate_inp.weight", {kD, 4}},
                 {"blk.0.exp_probs_b.bias", {4}},
                 {"blk.0.ffn_up_exps.weight", {kLat, 4, 4}},
                 {"blk.0.ffn_down_exps.weight", {4, kLat, 4}},
                 {"blk.0.ffn_latent_down.weight", {kD, kLat}},
                 {"blk.0.ffn_latent_up.weight", {kLat, kD}},
                 {"blk.0.ffn_up_shexp.weight", {kD, kSh}},
                 {"blk.0.ffn_down_shexp.weight", {kSh, kD}},
                 {"blk.1.attn_norm.weight", {kD}},
                 {"blk.1.attn_q.weight", {kD, kD}},
                 {"blk.1.attn_k.weight", {kD, 32}},
                 {"blk.1.attn_v.weight", {kD, 32}},
                 {"blk.1.attn_output.weight", {kD, kD}}};
    std::vector<std::string> toks(kV, "x");
    std::vector<int32_t> ttypes(kV, 1);
    toks[11] = "<|im_end|>", ttypes[11] = 3;

    tona::test::GgufWriter w;
    w.header(s.size(), 34);
    w.kv_str("general.architecture", "nemotron_h_moe");
    w.kv_u32("nemotron_h_moe.block_count", 2);
    w.kv_u32("nemotron_h_moe.context_length", 128);
    w.kv_u32("nemotron_h_moe.embedding_length", (uint32_t)kD);
    w.kv_arr_i32("nemotron_h_moe.feed_forward_length", {4, 0});
    w.kv_u32("nemotron_h_moe.attention.head_count", 2);
    w.kv_arr_i32("nemotron_h_moe.attention.head_count_kv", {0, 1});
    w.kv_f32("nemotron_h_moe.attention.layer_norm_rms_epsilon", 1e-5f);
    w.kv_u32("nemotron_h_moe.attention.key_length", 32);
    w.kv_u32("nemotron_h_moe.attention.value_length", 32);
    w.kv_u32("nemotron_h_moe.expert_count", 4);
    w.kv_u32("nemotron_h_moe.expert_group_count", 1);
    w.kv_u32("nemotron_h_moe.expert_gating_func", 2);
    w.kv_u32("nemotron_h_moe.vocab_size", (uint32_t)kV);
    w.kv_u32("nemotron_h_moe.ssm.conv_kernel", 4);
    w.kv_u32("nemotron_h_moe.ssm.state_size", 2);
    w.kv_u32("nemotron_h_moe.ssm.group_count", 2);
    w.kv_u32("nemotron_h_moe.ssm.inner_size", 64);
    w.kv_u32("nemotron_h_moe.ssm.time_step_rank", 2);
    w.kv_arr_i32("nemotron_h_moe.expert_feed_forward_length", {4, 0});
    w.kv_arr_i32("nemotron_h_moe.expert_used_count", {2, 0});
    w.kv_u32("nemotron_h_moe.expert_shared_feed_forward_length", (uint32_t)kSh);
    w.kv_u32("nemotron_h_moe.expert_shared_count", 1);
    w.kv_bool("nemotron_h_moe.expert_weights_norm", true);
    w.kv_f32("nemotron_h_moe.expert_weights_scale", 5.0f);
    w.kv_u32("nemotron_h_moe.moe_latent_size", (uint32_t)kLat);
    w.kv_u32("general.quantization_version", 2);
    w.kv_str("tokenizer.ggml.model", "gpt2");
    w.kv_str("tokenizer.ggml.pre", "pixtral");
    w.kv_arr_str("tokenizer.ggml.tokens", toks);
    w.kv_arr_i32("tokenizer.ggml.token_type", ttypes);
    w.kv_arr_str("tokenizer.ggml.merges", {});
    w.kv_u32("tokenizer.ggml.eos_token_id", 11);
    w.kv_u32("tokenizer.ggml.bos_token_id", 1);
    write_tensors(w, s, {}, 2002);
    const std::string path = (dir.path() / "bolt_64.gguf").string();
    w.save(path);
    return path;
}

void test_nvfp4(const tona::test::TempDir& dir) {
    const auto base = tona::load_model(write_bolt64(dir));
    const tona::Gguf gd(write_nvfp4_draft(dir));
    constexpr uint64_t kD = 64, kV = 32;
    std::vector<float> logits(7 * kV), hidden(7 * kD), anchor(kD);
    for (size_t i = 0; i < logits.size(); i++) logits[i] = 0.4f * std::sin((float)(i + 2) * 0.61f);
    for (size_t i = 0; i < hidden.size(); i++) hidden[i] = 0.1f * std::cos((float)(i + 1) * 0.19f);
    for (size_t i = 0; i < anchor.size(); i++) anchor[i] = 0.15f * std::sin((float)(i + 7) * 0.31f);
    run_case(*base, gd, logits, hidden, anchor, 1e-4f);
}

}  // namespace

int main() {
    return tona::test::run("cuda_lilicorr", [] {
        const tona::test::TempDir dir("cuda_lilicorr");
        test_f32_and_nan(dir);
        test_nvfp4(dir);
    });
}
