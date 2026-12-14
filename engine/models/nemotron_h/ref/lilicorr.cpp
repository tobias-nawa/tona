// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/nemotron_h/ref/lilicorr.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <stdexcept>

#include "base/nan_guard.h"
#include "cpu/team_pool.h"
#include "gguf/quant.h"
#include "models/ref/ref_ops.h"

namespace tona::ref {

namespace {

// 5-dim feature LayerNorm epsilon in llama.cpp build_lilicorr_scores (src/models/dflash.cpp)
constexpr float kFeatureNormEps = 1.0e-5f;

void layer_norm(float* x, int64_t n, float eps, const float* w, const float* b) {
    double sum = 0.0;
    for (int64_t i = 0; i < n; i++) sum += (double)x[i];
    const double mean = sum / (double)n;
    double var = 0.0;
    for (int64_t i = 0; i < n; i++) {
        const double d = (double)x[i] - mean;
        x[i] = (float)d;
        var += d * d;
    }
    const float inv = 1.0f / std::sqrt((float)(var / (double)n) + eps);
    for (int64_t i = 0; i < n; i++) x[i] = x[i] * inv * w[i] + b[i];
}

// Matches ggml_compute_forward_l2_norm_f32: x / max(||x||_2, eps)
void l2_norm(float* x, int64_t n, float eps) {
    double ss = 0.0;
    for (int64_t i = 0; i < n; i++) ss += (double)x[i] * x[i];
    const float inv = 1.0f / std::fmax(std::sqrt((float)ss), eps);
    for (int64_t i = 0; i < n; i++) x[i] *= inv;
}

double dot_f32(const float* a, const float* b, int64_t n) {
    double acc = 0.0;
    for (int64_t i = 0; i < n; i++) acc += (double)a[i] * b[i];
    return acc;
}

const float* clean_logit_row(const float* lg, int64_t V, std::vector<float>& buf, int64_t slot) {
    const size_t nans = tona::nan::count(lg, (size_t)V);
    if (nans == 0) return lg;
    buf.assign(lg, lg + V);
    tona::nan::clean(buf.data(), (size_t)V);
    tona::nan::report("LiLiCorr logits", nans, std::format("slot {}", slot));
    return buf.data();
}

std::vector<int32_t> top_k_descending(const float* lg, int64_t V, int64_t k) {
    std::vector<int32_t> cand;
    cand.reserve((size_t)k + 1);
    for (int64_t c = 0; c < V; c++) {
        if ((int64_t)cand.size() == k && !(lg[c] > lg[cand.back()])) continue;
        auto at =
            std::upper_bound(cand.begin(), cand.end(), (int32_t)c, [&](int32_t a, int32_t b) { return lg[a] > lg[b]; });
        cand.insert(at, (int32_t)c);
        if ((int64_t)cand.size() > k) cand.pop_back();
    }
    return cand;
}

// Upper bound on LiLiCorr scorer layer count before allocating layers_ (matches kMaxDraftLayers in dflash.cpp).
constexpr int64_t kMaxScorerLayers = 256;

void check_params(const Binder& b, const LiLiCorrParams& p) {
    b.check(p.block_size >= 2, "lilicorr: dflash.block_size must be at least 2");
    b.check(p.n_embd > 0 && p.hidden > 0 && p.top_k > 0, "lilicorr: embedding, hidden and top_k must be positive");
    b.check(p.heads > 0 && p.hidden % p.heads == 0, "lilicorr: hidden_size must be divisible by num_heads");
    b.check(p.layers > 0 && p.layers <= kMaxScorerLayers && static_cast<size_t>(p.layers) <= b.gguf().tensors().size(),
            "lilicorr: num_layers out of range");
    b.check(p.n_layer_base >= 0 && p.n_layer_base <= std::numeric_limits<int64_t>::max() - p.layers,
            "lilicorr: layer index overflow");
    b.check(p.factor_dim > 0 && p.mlp_hidden > 0, "lilicorr: factor_dim and mlp_hidden_size must be positive");
}

}  // namespace

LiLiCorr::Linear LiLiCorr::bind_linear(Binder& b, const std::string& prefix, int64_t in_dim, int64_t out_dim) {
    Linear L;
    L.w = b.need(prefix + ".weight", {(uint64_t)in_dim, (uint64_t)out_dim});
    L.bias = dequant_all(*b.need(prefix + ".bias", {(uint64_t)out_dim}));
    if (T s = b.optional(prefix + ".scale", {1})) {
        L.scale = dequant_all(*s)[0];
        L.has_scale = true;
    }
    return L;
}

void LiLiCorr::apply_linear(const Linear& L, const float* x, float* y, int64_t nb) {
    const int64_t in = (int64_t)L.w->dims[0], out = (int64_t)L.w->dims[1];
    const GgmlTypeInfo* ti = ggml_type_info(L.w->type);
    const int64_t row_bytes = in / ti->block_elems * ti->block_bytes;
    if (out <= 0) return;
    const int nt = static_cast<int>(std::min<int64_t>(cpu::default_threads(), out));
    cpu::TeamPool::instance().run(nt, [&](cpu::Team& team) {
        std::vector<float> row((size_t)in);
        team.blocks(out, [&](int64_t o) {
            dequantize_row(L.w->type, L.w->data + o * row_bytes, row.data(), in);
            const float bias = L.bias[(size_t)o];
            for (int64_t b = 0; b < nb; b++) {
                const float v = (float)dot_f32(row.data(), x + b * in, in);
                y[b * out + o] = (L.has_scale ? v * L.scale : v) + bias;
            }
        });
    });
}

LiLiCorr::LiLiCorr(Binder& b, const ModelBase& target, const LiLiCorrParams& p) : target_(target), p_(p) {
    check_params(b, p_);
    const int64_t S = p_.slots(), K = p_.top_k, N = p_.nodes(), H = p_.hidden;
    if (H != p_.n_embd) token_proj_ = bind_linear(b, "lilicorr.token_proj", p_.n_embd, H);
    pass_hidden_proj_ = bind_linear(b, "lilicorr.pass_hidden_proj", p_.n_embd, H);
    context_proj_ = bind_linear(b, "lilicorr.context_proj", p_.n_embd, H);

    const std::string feat_p = std::format("blk.{}.", p_.n_layer_base + p_.layers);
    feat_norm_w_ = dequant_all(*b.need(feat_p + "ffn_norm.weight", {5}));
    feat_norm_b_ = dequant_all(*b.need(feat_p + "ffn_norm.bias", {5}));
    feat_up_ = bind_linear(b, feat_p + "ffn_up", 5, H);
    feat_down_ = bind_linear(b, feat_p + "ffn_down", H, H);

    slot_emb_ = dequant_all(*b.need("lilicorr.slot_embedding.weight", {(uint64_t)H, (uint64_t)S}));
    rank_emb_ = dequant_all(*b.need("lilicorr.rank_embedding.weight", {(uint64_t)H, (uint64_t)K}));
    attn_bias_ = dequant_all(*b.need("lilicorr.attention_bias.bias", {(uint64_t)N, (uint64_t)N, (uint64_t)p_.heads}));

    for (int64_t i = 0; i < p_.layers; i++) {
        ScorerLayer L;
        const std::string bp = std::format("blk.{}.", p_.n_layer_base + i);
        L.attn_norm = dequant_all(*b.need(bp + "attn_norm.weight", {(uint64_t)H}));
        L.ffn_norm = dequant_all(*b.need(bp + "ffn_norm.weight", {(uint64_t)H}));
        L.in_proj = bind_linear(b, std::format("lilicorr.layers.{}.attn.in_proj", i), H, 3 * H);
        L.out_proj = bind_linear(b, bp + "attn_output", H, H);
        L.ffn_up = bind_linear(b, bp + "ffn_up", H, p_.mlp_hidden);
        L.ffn_down = bind_linear(b, bp + "ffn_down", p_.mlp_hidden, H);
        layers_.push_back(std::move(L));
    }

    out_norm_ = dequant_all(*b.need("lilicorr.output_norm.weight", {(uint64_t)H}));
    anchor_norm_ = dequant_all(*b.need("lilicorr.anchor_norm.weight", {(uint64_t)H}));
    factor_in_ = bind_linear(b, "lilicorr.factor_input_proj", 3 * H, H);
    out_head_ = bind_linear(b, "lilicorr.out_head", H, p_.factor_dim);
    in_head_ = bind_linear(b, "lilicorr.in_head", H, p_.factor_dim);
    anchor_out_head_ = bind_linear(b, "lilicorr.anchor_out_head", H, p_.factor_dim);
}

void LiLiCorr::build_candidates(const float* logits, LiLiCorrLattice& lat, std::vector<float>& features) const {
    const int64_t S = p_.slots(), K = p_.top_k;
    const int64_t V = (int64_t)target_.lm_head()->dims[1];
    if (V < K) throw std::runtime_error("LiLiCorr: vocabulary smaller than candidate_topk");
    lat.slots = S;
    lat.top_k = K;
    lat.candidates.resize((size_t)(S * K));
    features.resize((size_t)(S * K * 5));

    std::vector<float> clean_buf;
    for (int64_t s = 0; s < S; s++) {
        const float* lg = clean_logit_row(logits + s * V, V, clean_buf, s);
        const std::vector<int32_t> cand = top_k_descending(lg, V, K);
        const double mx = (double)lg[cand[0]];
        double z = 0.0;
        for (int64_t v = 0; v < V; v++) z += std::exp((double)lg[v] - mx);
        const double log_z = std::log(z);
        const double lp0 = ((double)lg[cand[0]] - mx) - log_z;
        for (int64_t r = 0; r < K; r++) {
            const int64_t node = s * K + r;
            lat.candidates[(size_t)node] = cand[(size_t)r];
            const double lp = ((double)lg[cand[(size_t)r]] - mx) - log_z;
            float* u = features.data() + node * 5;
            u[0] = (float)lp;
            u[1] = (float)std::exp(lp);
            u[2] = r == 0 ? 0.0f : (float)(lp - lp0);
            u[3] = K == 1 ? 0.0f : (float)r / (float)(K - 1);
            u[4] = r == 0 ? 1.0f : 0.0f;
        }
    }
}

void LiLiCorr::build_node_states(const LiLiCorrLattice& lat, const std::vector<float>& features,
                                 const float* pass_hidden, std::vector<float>& x) const {
    const int64_t S = p_.slots(), K = p_.top_k, N = p_.nodes(), H = p_.hidden, D = p_.n_embd;
    // Token embeddings for all N candidates
    const TensorInfo& emb = *target_.embedding_table();
    const int64_t row_bytes = type_row_bytes(emb.type, D);
    std::vector<float> tok_emb((size_t)(N * D));
    for (int64_t n = 0; n < N; n++)
        dequantize_row(emb.type, emb.data + (int64_t)lat.candidates[(size_t)n] * row_bytes, tok_emb.data() + n * D, D);
    x.resize((size_t)(N * H));
    if (token_proj_.w)
        apply_linear(token_proj_, tok_emb.data(), x.data(), N);
    else
        x = std::move(tok_emb);

    // Backbone hidden projection (once per slot, broadcast across K candidates)
    std::vector<float> pass_states((size_t)(S * H));
    apply_linear(pass_hidden_proj_, pass_hidden, pass_states.data(), S);

    // 5-dim feature LayerNorm + 2-layer SiLU MLP
    std::vector<float> fn = features;
    for (int64_t n = 0; n < N; n++)
        layer_norm(fn.data() + n * 5, 5, kFeatureNormEps, feat_norm_w_.data(), feat_norm_b_.data());
    std::vector<float> fh((size_t)(N * H)), feat_out((size_t)(N * H));
    apply_linear(feat_up_, fn.data(), fh.data(), N);
    for (float& v : fh) v = silu(v);
    apply_linear(feat_down_, fh.data(), feat_out.data(), N);

    // 4-stream node sum: token + pass_hidden + feature_mlp + slot_emb + rank_emb
    for (int64_t s = 0; s < S; s++) {
        const float* ps = pass_states.data() + s * H;
        const float* se = slot_emb_.data() + s * H;
        for (int64_t r = 0; r < K; r++) {
            const int64_t n = s * K + r;
            float* xn = x.data() + n * H;
            const float* fo = feat_out.data() + n * H;
            const float* re = rank_emb_.data() + r * H;
            for (int64_t c = 0; c < H; c++) xn[c] += ps[c] + fo[c] + se[c] + re[c];
        }
    }
}

void LiLiCorr::run_attention(const ScorerLayer& L, const std::vector<float>& norm_x, std::vector<float>& out) const {
    const int64_t N = p_.nodes(), H = p_.hidden, nh = p_.heads, hd = H / nh;
    std::vector<float> qkv((size_t)(N * 3 * H));
    apply_linear(L.in_proj, norm_x.data(), qkv.data(), N);
    const float scale = 1.0f / std::sqrt((float)hd);

    std::vector<float> ctx((size_t)(N * H), 0.0f);
    std::vector<double> w((size_t)N);
    for (int64_t h = 0; h < nh; h++) {
        const float* bh = attn_bias_.data() + h * N * N;
        for (int64_t qi = 0; qi < N; qi++) {
            const float* q = qkv.data() + qi * 3 * H + h * hd;
            const float* bq = bh + qi * N;
            double mx = -INFINITY;
            for (int64_t ki = 0; ki < N; ki++) {
                const float* k = qkv.data() + ki * 3 * H + H + h * hd;
                // attn_bias layout in GGUF is [key_node, query_node, head]
                w[(size_t)ki] = dot_f32(q, k, hd) * (double)scale + (double)bq[ki];
                mx = std::max(mx, w[(size_t)ki]);
            }
            double sum = 0.0;
            for (double& e : w) sum += (e = std::exp(e - mx));
            float* dst = ctx.data() + qi * H + h * hd;
            for (int64_t ki = 0; ki < N; ki++) {
                const float* v = qkv.data() + ki * 3 * H + 2 * H + h * hd;
                const float p = (float)(w[(size_t)ki] / sum);
                for (int64_t d = 0; d < hd; d++) dst[d] += p * v[d];
            }
        }
    }
    out.resize((size_t)(N * H));
    apply_linear(L.out_proj, ctx.data(), out.data(), N);
}

void LiLiCorr::run_layer(const ScorerLayer& L, std::vector<float>& x) const {
    const int64_t N = p_.nodes(), H = p_.hidden;
    std::vector<float> h = x;
    for (int64_t n = 0; n < N; n++) rms_norm(h.data() + n * H, H, p_.rms_eps, L.attn_norm.data());
    std::vector<float> attn_out;
    run_attention(L, h, attn_out);
    for (size_t i = 0; i < x.size(); i++) x[i] += attn_out[i];

    h = x;
    for (int64_t n = 0; n < N; n++) rms_norm(h.data() + n * H, H, p_.rms_eps, L.ffn_norm.data());
    std::vector<float> mid((size_t)(N * p_.mlp_hidden)), mlp_out((size_t)(N * H));
    apply_linear(L.ffn_up, h.data(), mid.data(), N);
    for (float& v : mid) v = silu(v);
    apply_linear(L.ffn_down, mid.data(), mlp_out.data(), N);
    for (size_t i = 0; i < x.size(); i++) x[i] += mlp_out[i];
}

void LiLiCorr::score_lattice(const std::vector<float>& x, const std::vector<float>& anchor,
                             LiLiCorrLattice& lat) const {
    const int64_t S = p_.slots(), K = p_.top_k, N = p_.nodes(), H = p_.hidden, F = p_.factor_dim;
    std::vector<float> factor_in((size_t)(N * 3 * H));
    for (int64_t n = 0; n < N; n++) {
        const float* xn = x.data() + n * H;
        float* dst = factor_in.data() + n * 3 * H;
        for (int64_t c = 0; c < H; c++) {
            dst[c] = xn[c];
            dst[H + c] = anchor[(size_t)c];
            dst[2 * H + c] = xn[c] * anchor[(size_t)c];
        }
    }
    std::vector<float> factors((size_t)(N * H));
    apply_linear(factor_in_, factor_in.data(), factors.data(), N);
    for (float& v : factors) v = silu(v);

    std::vector<float> out_v((size_t)(N * F)), in_v((size_t)(N * F)), anchor_v((size_t)F);
    apply_linear(out_head_, factors.data(), out_v.data(), N);
    apply_linear(in_head_, factors.data(), in_v.data(), N);
    apply_linear(anchor_out_head_, anchor.data(), anchor_v.data(), 1);
    for (int64_t n = 0; n < N; n++) {
        l2_norm(out_v.data() + n * F, F, p_.vector_eps);
        l2_norm(in_v.data() + n * F, F, p_.vector_eps);
    }
    l2_norm(anchor_v.data(), F, p_.vector_eps);

    lat.first_scores.resize((size_t)K);
    for (int64_t j = 0; j < K; j++)
        lat.first_scores[(size_t)j] = (float)(dot_f32(anchor_v.data(), in_v.data() + j * F, F) * p_.logit_scale);
    lat.trans_scores.resize((size_t)((S - 1) * K * K));
    for (int64_t s = 1; s < S; s++)
        for (int64_t i = 0; i < K; i++) {
            const float* prev = out_v.data() + ((s - 1) * K + i) * F;
            float* row = lat.trans_scores.data() + ((s - 1) * K + i) * K;
            for (int64_t j = 0; j < K; j++)
                row[j] = (float)(dot_f32(prev, in_v.data() + (s * K + j) * F, F) * p_.logit_scale);
        }
}

void LiLiCorr::greedy_walk(LiLiCorrLattice& lat) {
    lat.tokens.resize((size_t)lat.slots);
    lat.probs.resize((size_t)lat.slots);
    int64_t pred = 0;
    for (int64_t s = 0; s < lat.slots; s++) {
        const float* sc =
            s == 0 ? lat.first_scores.data() : lat.trans_scores.data() + ((s - 1) * lat.top_k + pred) * lat.top_k;
        int64_t best = 0;
        for (int64_t j = 1; j < lat.top_k; j++)
            if (sc[j] > sc[best]) best = j;
        double z = 0.0;
        for (int64_t j = 0; j < lat.top_k; j++) z += std::exp((double)sc[j] - (double)sc[best]);
        lat.tokens[(size_t)s] = lat.candidates[(size_t)(s * lat.top_k + best)];
        lat.probs[(size_t)s] = (float)(1.0 / z);
        pred = best;
    }
}

LiLiCorrLattice LiLiCorr::evaluate(const float* logits, const float* pass_hidden, const float* anchor_ctx) const {
    if (!logits || !pass_hidden || !anchor_ctx)
        throw std::runtime_error("LiLiCorr: logits, pass_hidden and anchor_ctx are required");
    LiLiCorrLattice lat;
    std::vector<float> features;
    build_candidates(logits, lat, features);

    std::vector<float> x;
    build_node_states(lat, features, pass_hidden, x);

    std::vector<float> anchor((size_t)p_.hidden);
    apply_linear(context_proj_, anchor_ctx, anchor.data(), 1);

    for (const ScorerLayer& L : layers_) run_layer(L, x);

    const int64_t N = p_.nodes(), H = p_.hidden;
    for (int64_t n = 0; n < N; n++) rms_norm(x.data() + n * H, H, p_.rms_eps, out_norm_.data());
    rms_norm(anchor.data(), H, p_.rms_eps, anchor_norm_.data());

    score_lattice(x, anchor, lat);
    greedy_walk(lat);
    return lat;
}

std::vector<int32_t> LiLiCorr::select(const float* logits, const float* pass_hidden, const float* anchor_ctx,
                                      std::vector<float>* probs, LiLiCorrLattice* lattice) const {
    LiLiCorrLattice lat = evaluate(logits, pass_hidden, anchor_ctx);
    if (probs) *probs = lat.probs;
    std::vector<int32_t> tokens = lat.tokens;
    if (lattice) *lattice = std::move(lat);
    return tokens;
}

}  // namespace tona::ref
