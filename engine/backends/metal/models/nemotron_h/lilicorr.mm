// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "backends/metal/models/nemotron_h/lilicorr.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <stdexcept>

#include "backends/metal/kernels/params.h"
#include "backends/metal/switches.h"

namespace tona::metal::nh {

namespace {

constexpr float kFeatureNormEps = 1.0e-5f;
MTLSize n1(uint64_t n) { return MTLSizeMake(n, 1, 1); }
uint64_t ceil_div(uint64_t a, uint64_t b) { return (a + b - 1) / b; }

ref::LiLiCorrParams read_params(const Gguf& g, int64_t d, int64_t n_layer_base, int block_size, float eps) {
    ref::LiLiCorrParams p;
    p.n_embd = d;
    p.n_layer_base = n_layer_base;
    p.block_size = block_size;
    p.hidden = (int64_t)g.get_uint("lilicorr.hidden_size");
    p.top_k = (int64_t)g.get_uint("lilicorr.candidate_topk");
    p.heads = (int64_t)g.get_uint("lilicorr.num_heads");
    p.layers = (int64_t)g.get_uint("lilicorr.num_layers");
    p.factor_dim = (int64_t)g.get_uint("lilicorr.factor_dim");
    p.mlp_hidden = (int64_t)g.get_uint("lilicorr.mlp_hidden_size");
    p.rms_eps = eps;
    p.vector_eps = g.has("lilicorr.vector_eps") ? (float)g.get_float("lilicorr.vector_eps") : 1.0e-4f;
    p.logit_scale = g.has("lilicorr.logit_scale") ? (float)g.get_float("lilicorr.logit_scale") : 8.0f;
    return p;
}

}  // namespace

LiLiCorrPass::Linear LiLiCorrPass::bind_linear(Binder& b, const std::string& prefix, int64_t in_dim, int64_t out_dim) {
    Linear L;
    L.w = b.need(prefix + ".weight", {(uint64_t)in_dim, (uint64_t)out_dim});
    L.bias = b.need(prefix + ".bias", {(uint64_t)out_dim});
    L.scale = b.optional(prefix + ".scale", {1});
    return L;
}

LiLiCorrPass::LiLiCorrPass(Device& dev, Weights& w, Binder& b, const Gguf& g, const NemotronHMoeModel& m,
                           const LiLiCorrInit& init)
    : dev_(dev),
      w_(w),
      vocab_(m.hp().vocab),
      p_(read_params(g, m.hp().d, init.n_layer_base, init.block_size, init.rms_eps)) {
    const int64_t S = p_.slots(), K = p_.top_k, N = p_.nodes(), H = p_.hidden, hd = H / p_.heads;
    if (K > (int64_t)LC_TOPK_MAX || (hd != 128 && hd > 32))
        throw std::runtime_error("Metal LiLiCorr: unsupported top_k or head dim");
    // f32 accumulators (mma = false) for scorer precision; gemm handles N >= 16 on simdgroup_float8x8
    mvc_ = {false, false, 4, mv5_from_env(), 0, vocab_, 0};
    if (H != p_.n_embd) token_proj_ = bind_linear(b, "lilicorr.token_proj", p_.n_embd, H);
    pass_hidden_proj_ = bind_linear(b, "lilicorr.pass_hidden_proj", p_.n_embd, H);
    context_proj_ = bind_linear(b, "lilicorr.context_proj", p_.n_embd, H);

    const std::string fp = std::format("blk.{}.", p_.n_layer_base + p_.layers);
    feat_norm_w_ = b.need(fp + "ffn_norm.weight", {5});
    feat_norm_b_ = b.need(fp + "ffn_norm.bias", {5});
    feat_up_w_ = b.need(fp + "ffn_up.weight", {5, (uint64_t)H});
    feat_up_b_ = b.need(fp + "ffn_up.bias", {(uint64_t)H});
    feat_down_ = bind_linear(b, fp + "ffn_down", H, H);

    slot_emb_ = b.need("lilicorr.slot_embedding.weight", {(uint64_t)H, (uint64_t)S});
    rank_emb_ = b.need("lilicorr.rank_embedding.weight", {(uint64_t)H, (uint64_t)K});
    attn_bias_ = b.need("lilicorr.attention_bias.bias", {(uint64_t)N, (uint64_t)N, (uint64_t)p_.heads});

    layers_.resize((size_t)p_.layers);
    for (int64_t i = 0; i < p_.layers; i++) {
        ScorerLayer& L = layers_[(size_t)i];
        const std::string bp = std::format("blk.{}.", p_.n_layer_base + i);
        L.attn_norm = b.need(bp + "attn_norm.weight", {(uint64_t)H});
        L.ffn_norm = b.need(bp + "ffn_norm.weight", {(uint64_t)H});
        L.in_proj = bind_linear(b, std::format("lilicorr.layers.{}.attn.in_proj", i), H, 3 * H);
        L.out_proj = bind_linear(b, bp + "attn_output", H, H);
        L.ffn_up = bind_linear(b, bp + "ffn_up", H, p_.mlp_hidden);
        L.ffn_down = bind_linear(b, bp + "ffn_down", p_.mlp_hidden, H);
    }

    out_norm_ = b.need("lilicorr.output_norm.weight", {(uint64_t)H});
    anchor_norm_ = b.need("lilicorr.anchor_norm.weight", {(uint64_t)H});
    factor_in_ = bind_linear(b, "lilicorr.factor_input_proj", 3 * H, H);
    out_head_ = bind_linear(b, "lilicorr.out_head", H, p_.factor_dim);
    in_head_ = bind_linear(b, "lilicorr.in_head", H, p_.factor_dim);
    anchor_out_head_ = bind_linear(b, "lilicorr.anchor_out_head", H, p_.factor_dim);
    alloc_scratch();
}

void LiLiCorrPass::alloc_scratch() {
    const uint64_t S = (uint64_t)p_.slots(), K = (uint64_t)p_.top_k, N = (uint64_t)p_.nodes();
    const uint64_t H = (uint64_t)p_.hidden, D = (uint64_t)p_.n_embd, F = (uint64_t)p_.factor_dim;
    topk_groups_ = (uint32_t)std::min<uint64_t>(128, std::max<uint64_t>(1, ceil_div(vocab_, 256)));
    topk_per_ = (uint32_t)ceil_div(vocab_, topk_groups_);
    part_id_ = dev_.floats(S * topk_groups_ * K);
    part_val_ = dev_.floats(S * topk_groups_ * K);
    part_ms_ = dev_.floats(S * topk_groups_ * 2);
    cand_ = dev_.floats(N);
    feat_ = dev_.floats(N * 5);

    tok_emb_ = dev_.floats(N * D);
    x_ = dev_.floats(N * H);
    pass_h_ = dev_.floats(S * H);
    fh_ = dev_.floats(N * H);
    feat_out_ = dev_.floats(N * H);
    anchor_ = dev_.floats(H);

    h_norm_ = dev_.floats(N * H);
    qkv_ = dev_.floats(N * 3 * H);
    ctx_ = dev_.floats(N * H);
    tmp_ = dev_.floats(N * H);
    mid_ = dev_.floats(N * (uint64_t)p_.mlp_hidden);

    fcat_ = dev_.floats(N * 3 * H);
    factors_ = dev_.floats(N * H);
    out_v_ = dev_.floats(N * F);
    in_v_ = dev_.floats(N * F);
    anc_v_ = dev_.floats(F);
    first_scores_ = dev_.floats(K);
    trans_scores_ = dev_.floats((S > 1 ? S - 1 : 1) * K * K);

    lat_.slots = p_.slots();
    lat_.top_k = p_.top_k;
    lat_.candidates.resize((size_t)N);
    lat_.first_scores.resize((size_t)K);
    lat_.trans_scores.resize((size_t)((p_.slots() - 1) * p_.top_k * p_.top_k));
}

void LiLiCorrPass::linear(Dispatch& d, const Linear& L, const Buf& x, const Buf& y, int nb) {
    const Mat mat = w_.mat(L.w);
    MvConfig c = mvc_;
    c.gemm = nb >= 16 && mat.k % 32 == 0 && mat.rows >= 16;
    metal::mv(d, c, mat, x, y, nb);
    const Buf bias = w_.vec(L.bias);
    const Buf scale = L.scale ? w_.vec(L.scale) : bias;
    const uint32_t total = mat.rows * (uint32_t)nb;
    d.run("lc_scale_add_bias", {y, scale, bias}, LcBiasParams{mat.rows, (uint32_t)nb, L.scale ? 1u : 0u},
          n1(ceil_div(total, 256)), n1(256));
}

void LiLiCorrPass::rms(Dispatch& d, const Buf& x, const Buf& y, T w, int nb) {
    const uint32_t H = (uint32_t)p_.hidden;
    d.run("rms_rows", {x, y, w_.vec(w)}, NormParams{H, H, H, H, 1, 1, p_.rms_eps, 1.0f}, n1(nb), n1(256));
}

void LiLiCorrPass::scorer_layer(Dispatch& d, const ScorerLayer& L) {
    const int N = (int)p_.nodes();
    const uint32_t H = (uint32_t)p_.hidden, nh = (uint32_t)p_.heads, hd = H / nh;
    rms(d, x_, h_norm_, L.attn_norm, N);
    linear(d, L.in_proj, h_norm_, qkv_, N);
    const LcAttnParams ap{(uint32_t)N, H, nh, hd, 1.0f / std::sqrt((float)hd)};
    d.run(hd == 128 ? "lc_attn_128" : "lc_attn_gen", {qkv_, w_.vec(attn_bias_), ctx_}, ap, MTLSizeMake(N, nh, 1),
          n1(32));
    linear(d, L.out_proj, ctx_, tmp_, N);
    d.run("add_rows", {x_, tmp_}, (uint32_t)(N * H), n1(ceil_div((uint64_t)N * H, 256)), n1(256));

    rms(d, x_, h_norm_, L.ffn_norm, N);
    linear(d, L.ffn_up, h_norm_, mid_, N);
    const uint32_t nmid = (uint32_t)(N * p_.mlp_hidden);
    d.run("silu_scale", {mid_}, ScaleParams{nmid, 1.0f}, n1(ceil_div(nmid, 256)), n1(256));
    linear(d, L.ffn_down, mid_, tmp_, N);
    d.run("add_rows", {x_, tmp_}, (uint32_t)(N * H), n1(ceil_div((uint64_t)N * H, 256)), n1(256));
}

void LiLiCorrPass::score_lattice(Dispatch& d) {
    const int N = (int)p_.nodes();
    const uint32_t S = (uint32_t)p_.slots(), K = (uint32_t)p_.top_k;
    const uint32_t H = (uint32_t)p_.hidden, F = (uint32_t)p_.factor_dim;
    d.run("lc_factor_cat", {x_, anchor_, fcat_}, LcFeatParams{(uint32_t)N, H, 0.f}, MTLSizeMake(ceil_div(H, 256), N, 1),
          n1(256));
    linear(d, factor_in_, fcat_, factors_, N);
    d.run("silu_scale", {factors_}, ScaleParams{(uint32_t)(N * H), 1.0f}, n1(ceil_div((uint64_t)N * H, 256)), n1(256));
    linear(d, out_head_, factors_, out_v_, N);
    linear(d, in_head_, factors_, in_v_, N);
    linear(d, anchor_out_head_, anchor_, anc_v_, 1);
    d.run("lc_l2_norm", {out_v_}, LcL2Params{(uint32_t)N, F, p_.vector_eps}, n1(N), n1(256));
    d.run("lc_l2_norm", {in_v_}, LcL2Params{(uint32_t)N, F, p_.vector_eps}, n1(N), n1(256));
    d.run("lc_l2_norm", {anc_v_}, LcL2Params{1u, F, p_.vector_eps}, n1(1), n1(256));
    const LcScoreParams sp{S, K, F, p_.logit_scale};
    d.run("lc_score_first", {anc_v_, in_v_, first_scores_}, sp, n1(K), n1(256));
    if (S > 1) d.run("lc_score_trans", {out_v_, in_v_, trans_scores_}, sp, MTLSizeMake(K, K, S - 1), n1(256));
}

void LiLiCorrPass::encode(id<MTLComputeCommandEncoder> enc, const LiLiCorrIn& in) {
    Dispatch d{enc, dev_};
    const uint32_t S = (uint32_t)p_.slots(), K = (uint32_t)p_.top_k, N = (uint32_t)p_.nodes();
    const uint32_t H = (uint32_t)p_.hidden, D = (uint32_t)p_.n_embd;
    const LcTopkParams tp{vocab_, S, K, topk_groups_, topk_per_};
    d.run("lc_topk_part", {in.logits, part_id_, part_val_, part_ms_}, tp, MTLSizeMake(topk_groups_, S, 1), n1(256));
    d.run("lc_topk_join", {part_id_, part_val_, part_ms_, cand_, feat_}, tp, n1(S), n1(256));

    const Buf emb_dst = token_proj_.w ? tok_emb_ : x_;
    d.run("gather_" + in.tok_emb.kernel_type, {in.tok_emb.w, cand_, emb_dst}, GatherParams{D, in.tok_emb.row_bytes, 1},
          MTLSizeMake(ceil_div(D / 8, 64), N, 1), n1(64));
    if (token_proj_.w) linear(d, token_proj_, tok_emb_, x_, (int)N);
    linear(d, pass_hidden_proj_, in.hidden, pass_h_, (int)S);
    d.run("lc_feat_ln_up_silu",
          {feat_, w_.vec(feat_norm_w_), w_.vec(feat_norm_b_), w_.vec(feat_up_w_), w_.vec(feat_up_b_), fh_},
          LcFeatParams{N, H, kFeatureNormEps}, MTLSizeMake(ceil_div(H, 256), N, 1), n1(256));
    linear(d, feat_down_, fh_, feat_out_, (int)N);
    d.run("lc_node_sum", {x_, pass_h_, feat_out_, w_.vec(slot_emb_), w_.vec(rank_emb_)}, LcSumParams{S, K, H},
          MTLSizeMake(ceil_div(H, 256), N, 1), n1(256));
    linear(d, context_proj_, in.anchor, anchor_, 1);

    for (const ScorerLayer& L : layers_) scorer_layer(d, L);
    rms(d, x_, x_, out_norm_, (int)N);
    rms(d, anchor_, anchor_, anchor_norm_, 1);
    score_lattice(d);
}

void LiLiCorrPass::finish() {
    std::memcpy(lat_.candidates.data(), cand_.i32(), lat_.candidates.size() * sizeof(int32_t));
    std::memcpy(lat_.first_scores.data(), first_scores_.f32(), lat_.first_scores.size() * sizeof(float));
    if (!lat_.trans_scores.empty())
        std::memcpy(lat_.trans_scores.data(), trans_scores_.f32(), lat_.trans_scores.size() * sizeof(float));
    // Same greedy walk as cpu/lilicorr.cpp LiLiCorr::greedy_walk (avoids linking tona_cpu into tona_backend_metal)
    lat_.tokens.resize((size_t)lat_.slots);
    lat_.probs.resize((size_t)lat_.slots);
    int64_t pred = 0;
    for (int64_t s = 0; s < lat_.slots; s++) {
        const float* sc =
            s == 0 ? lat_.first_scores.data() : lat_.trans_scores.data() + ((s - 1) * lat_.top_k + pred) * lat_.top_k;
        int64_t best = 0;
        for (int64_t j = 1; j < lat_.top_k; j++)
            if (sc[j] > sc[best]) best = j;
        double z = 0.0;
        for (int64_t j = 0; j < lat_.top_k; j++) z += std::exp((double)sc[j] - (double)sc[best]);
        lat_.tokens[(size_t)s] = lat_.candidates[(size_t)(s * lat_.top_k + best)];
        lat_.probs[(size_t)s] = (float)(1.0 / z);
        pred = best;
    }
}

}  // namespace tona::metal::nh
