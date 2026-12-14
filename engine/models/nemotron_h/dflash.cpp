// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/nemotron_h/dflash.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <stdexcept>
#include <string>

#include "base/nan_guard.h"
#include "cpu/team_pool.h"
#include "gguf/quant.h"
#include "models/binder.h"
#include "models/ref/ref_ops.h"

namespace tona::ref {

namespace {

// NeoX RoPE over all n dimensions (M-RoPE with sections [n/2, 0, 0, 0] is exactly this; no YaRN table on drafters)
void draft_rope(float* x, int64_t n, int64_t pos, float base) {
    const int64_t half = n / 2;
    for (int64_t i = 0; i < half; i++) {
        const double theta = (double)pos * std::pow((double)base, -2.0 * i / n);
        const double c = std::cos(theta), s = std::sin(theta);
        const double x0 = x[i], x1 = x[i + half];
        x[i] = (float)(x0 * c - x1 * s);
        x[i + half] = (float)(x0 * s + x1 * c);
    }
}

// Y[b] = W X[b] (* scale if non-null) for nb vectors; every row is unpacked once. When scale is null, no extra
// multiply happens so DFlash2 stays bit-identical.
void matmul(const TensorInfo& w, const float* X, float* Y, int nb, const float* scale = nullptr) {
    const int64_t in = (int64_t)w.dims[0], out = (int64_t)w.dims[1];
    const GgmlTypeInfo* ti = ggml_type_info(w.type);
    const int64_t row_bytes = in / ti->block_elems * ti->block_bytes;
    if (out <= 0) return;
    const int nt = static_cast<int>(std::min<int64_t>(cpu::default_threads(), out));
    cpu::TeamPool::instance().run(nt, [&](cpu::Team& team) {
        std::vector<float> row(static_cast<size_t>(in));
        team.blocks(out, [&](int64_t o) {
            dequantize_row(w.type, w.data + o * row_bytes, row.data(), in);
            for (int b = 0; b < nb; b++) {
                double acc = 0;
                const float* x = X + (int64_t)b * in;
                for (int64_t i = 0; i < in; i++) acc += (double)row[i] * x[i];
                const float v = (float)acc;
                Y[(int64_t)b * out + o] = scale ? v * *scale : v;
            }
        });
    });
}

// A NaN logit breaks the order of the selector's list, which must hold top_k_ valid entries: the row without NaN (a
// copy in buf, only if there is NaN), the NaN reported
const float* nan_free_row(const float* lg, int64_t V, std::vector<float>& buf, int64_t position) {
    const size_t nan = tona::nan::count(lg, (size_t)V);
    if (nan == 0) return lg;
    buf.assign(lg, lg + V);
    tona::nan::clean(buf.data(), (size_t)V);
    tona::nan::report("DFlash selector logits", nan, std::format("position {}", position));
    return buf.data();
}

void read_opt_scale(Binder& b, const std::string& name, float& val, bool& has) {
    if (T s = b.optional(name, {1})) val = dequant_all(*s)[0], has = true;
}

LiLiCorrParams read_lilicorr_params(const Gguf& g, int64_t d, int64_t n_layer, int block_size, float eps) {
    LiLiCorrParams p;
    p.n_embd = d;
    p.n_layer_base = n_layer;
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

// Upper bound on drafter layer count before allocating layers_ (published DFlash drafters use 1 to 8 layers).
constexpr uint64_t kMaxDraftLayers = 256;

int32_t validate_target_indices(const std::vector<int64_t>& target_layers, uint32_t n_target_layers, uint64_t raw_mask,
                                uint64_t emb_vocab) {
    if (target_layers.empty()) throw std::runtime_error("DFlash: shapes do not match the target model");
    for (int64_t layer : target_layers)
        if (layer < 0 || layer >= static_cast<int64_t>(n_target_layers))
            throw std::runtime_error("DFlash: target_layers entry out of range");
    if (raw_mask > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) || raw_mask >= emb_vocab)
        throw std::runtime_error("DFlash: mask_token_id out of vocabulary bounds");
    return static_cast<int32_t>(raw_mask);
}

}  // namespace

uint64_t DFlash::read_hparams(const Gguf& g) {
    if (g.get_string("general.architecture") != "dflash") throw std::runtime_error("DFlash: not a dflash file");
    d_ = (int64_t)g.get_uint("dflash.embedding_length");
    n_head_ = (int64_t)g.get_uint("dflash.attention.head_count");
    n_kv_ = (int64_t)g.get_uint("dflash.attention.head_count_kv");
    hd_ = (int64_t)g.get_uint("dflash.attention.key_length");
    ff_ = (int64_t)g.get_uint("dflash.feed_forward_length");
    n_swa_ = g.has("dflash.attention.sliding_window") ? (int64_t)g.get_uint("dflash.attention.sliding_window") : 0;
    const uint64_t raw_bs = g.has("dflash.block_size") ? g.get_uint("dflash.block_size") : 16u;
    if (raw_bs < 2u || raw_bs > (uint64_t)std::numeric_limits<int>::max())
        throw std::runtime_error("DFlash: invalid block_size");
    block_size_ = (int)raw_bs;
    is_dspark_ = g.has("dflash.has_markov_context") && std::get<bool>(g.kv().at("dflash.has_markov_context").v);
    block_kernel_ = g.has("dflash.conv_kernel_size") ? (int64_t)g.get_uint("dflash.conv_kernel_size") : 0;
    group_ = g.has("dflash.conv_group_size") ? (int64_t)g.get_uint("dflash.conv_group_size") : 0;
    rank_ = g.has("dflash.selector_rank") ? (int64_t)g.get_uint("dflash.selector_rank") : 0;
    top_k_ = g.has("dflash.selector_top_k") ? (int64_t)g.get_uint("dflash.selector_top_k") : 0;
    eps_ = (float)g.get_float("dflash.attention.layer_norm_rms_epsilon");
    rope_base_ = (float)g.get_float("dflash.rope.freq_base");
    target_layers_ = g.get_int_array("dflash.target_layers");
    return g.get_uint("tokenizer.ggml.mask_token_id");
}

void DFlash::bind_head(Binder& b, const Gguf& g, int64_t n_layer, bool has_lc) {
    if (has_lc) {
        lilicorr_ = std::make_unique<LiLiCorr>(b, target_, read_lilicorr_params(g, d_, n_layer, block_size_, eps_));
        const size_t ring_rows = (size_t)block_size_ + 1;
        g_ring_.assign(ring_rows * (size_t)d_, 0.0f);
        g_pos_.assign(ring_rows, -1);
        return;
    }
    const uint64_t V = target_.lm_head()->dims[1];
    sel_hidden_ = b.need("selector_hidden.weight", {(uint64_t)d_, (uint64_t)rank_});
    sel_prev_ = b.need("selector_predecessor.weight", {(uint64_t)rank_, V});
    sel_next_ = b.need("selector_successor.weight", {(uint64_t)rank_, V});
}

void DFlash::check_target_shapes(uint64_t raw_mask) {
    if (!target_.embedding_table() || !target_.lm_head() || d_ != (int64_t)target_.dims().d_model)
        throw std::runtime_error("DFlash: shapes do not match the target model");
    mask_token_ =
        validate_target_indices(target_layers_, target_.dims().n_layer, raw_mask, target_.embedding_table()->dims[1]);
    if (n_head_ <= 0 || n_kv_ <= 0 || n_head_ % n_kv_ != 0 || hd_ <= 0 || block_size_ < 2)
        throw std::runtime_error("DFlash: invalid attention heads, head dim, or block_size");
    if (!is_dspark_ && (block_kernel_ != 2 || group_ <= 0 || d_ % group_ != 0))
        throw std::runtime_error("DFlash: shapes do not match the target model");
}

bool DFlash::validate_head_kind(const Gguf& g) const {
    if (g.has("dflash.attention.causal") && std::get<bool>(g.kv().at("dflash.attention.causal").v))
        throw std::runtime_error("DFlash: causal drafters are not supported");
    if (is_dspark_) return false;
    const bool has_lc = g.has("lilicorr.candidate_topk") && g.get_uint("lilicorr.candidate_topk") > 0;
    if (has_lc && top_k_ > 0) throw std::runtime_error("DFlash: file declares both DFlash2 selector and LiLiCorr");
    if (!has_lc && (rank_ <= 0 || top_k_ <= 0))
        throw std::runtime_error("DFlash: file has neither DFlash2 selector nor LiLiCorr head");
    if (!has_lc && top_k_ > static_cast<int64_t>(target_.lm_head()->dims[1]))
        throw std::runtime_error("DFlash: selector_top_k exceeds target vocabulary");
    return has_lc;
}

DFlash::DFlash(const Gguf& g, const ModelBase& target) : target_(target) {
    check_target_shapes(read_hparams(g));
    const bool has_lc = validate_head_kind(g);
    if (is_dspark_) return;  // GPU backend binds and executes DSpark tensors directly
    const uint64_t raw_layers = g.get_uint("dflash.block_count");
    if (raw_layers == 0 || raw_layers > kMaxDraftLayers) throw std::runtime_error("DFlash: block_count out of range");
    const int64_t n_layer = static_cast<int64_t>(raw_layers);
    Binder b(g, "DFlash");
    const uint64_t d_in = (uint64_t)target_layers_.size() * (uint64_t)d_;
    fc_ = b.need("fc.weight", {d_in, (uint64_t)d_});
    read_opt_scale(b, "fc.scale", fc_scale_, has_fc_scale_);
    enc_norm_ = dequant_all(*b.need("enc.output_norm.weight", {(uint64_t)d_}));
    out_norm_ = dequant_all(*b.need("output_norm.weight", {(uint64_t)d_}));
    bind_layers(b, n_layer);
    bind_head(b, g, n_layer, has_lc);
    b.expect_all_used();
}

void DFlash::bind_layers(Binder& b, int64_t n_layer) {
    const uint64_t D = (uint64_t)d_, QD = (uint64_t)(n_head_ * hd_), KVD = (uint64_t)(n_kv_ * hd_);
    const uint64_t P = (uint64_t)(2 * block_kernel_ * (d_ / group_));
    layers_.resize((size_t)n_layer);
    for (int64_t l = 0; l < n_layer; l++) {
        Layer& L = layers_[(size_t)l];
        const std::string p = "blk." + std::to_string(l) + ".";
        L.attn_norm = b.need(p + "attn_norm.weight", {D});
        L.q = b.need(p + "attn_q.weight", {D, QD});
        L.k = b.need(p + "attn_k.weight", {D, KVD});
        L.v = b.need(p + "attn_v.weight", {D, KVD});
        L.o = b.need(p + "attn_output.weight", {QD, D});
        read_opt_scale(b, p + "attn_q.scale", L.q_scale, L.has_q_scale);
        read_opt_scale(b, p + "attn_k.scale", L.k_scale, L.has_k_scale);
        read_opt_scale(b, p + "attn_v.scale", L.v_scale, L.has_v_scale);
        read_opt_scale(b, p + "attn_output.scale", L.o_scale, L.has_o_scale);
        L.q_norm = b.need(p + "attn_q_norm.weight", {(uint64_t)hd_});
        L.k_norm = b.need(p + "attn_k_norm.weight", {(uint64_t)hd_});
        if (T sinks = b.optional(p + "attn_sinks.weight", {(uint64_t)n_head_})) L.attn_sinks = dequant_all(*sinks);
        L.ffn_norm = b.need(p + "ffn_norm.weight", {D});
        L.gate = b.need(p + "ffn_gate.weight", {D, (uint64_t)ff_});
        L.up = b.need(p + "ffn_up.weight", {D, (uint64_t)ff_});
        L.down = b.need(p + "ffn_down.weight", {(uint64_t)ff_, D});
        read_opt_scale(b, p + "ffn_gate.scale", L.gate_scale, L.has_gate_scale);
        read_opt_scale(b, p + "ffn_up.scale", L.up_scale, L.has_up_scale);
        read_opt_scale(b, p + "ffn_down.scale", L.down_scale, L.has_down_scale);
        L.attn_conv_base = b.need(p + "attn_conv_base", {D, (uint64_t)block_kernel_, 2});
        L.attn_conv_proj = b.need(p + "attn_conv_proj.weight", {D, P});
        L.ffn_conv_base = b.need(p + "ffn_conv_base", {D, (uint64_t)block_kernel_, 2});
        L.ffn_conv_proj = b.need(p + "ffn_conv_proj.weight", {D, P});
        L.attn_norm_w = dequant_all(*L.attn_norm), L.q_norm_w = dequant_all(*L.q_norm);
        L.k_norm_w = dequant_all(*L.k_norm), L.ffn_norm_w = dequant_all(*L.ffn_norm);
        L.attn_base = dequant_all(*L.attn_conv_base), L.ffn_base = dequant_all(*L.ffn_conv_base);
    }
}

void DFlash::reset() {
    for (auto& L : layers_) L.K.clear(), L.V.clear();
    std::fill(g_pos_.begin(), g_pos_.end(), -1);
}

// k: n_kv heads of hd each; norm per head, RoPE at pos
void DFlash::kv_rope_norm(Layer& L, float* k, int64_t pos) const {
    for (int64_t h = 0; h < n_kv_; h++) {
        rms_norm(k + h * hd_, hd_, eps_, L.k_norm_w.data());
        draft_rope(k + h * hd_, hd_, pos, rope_base_);
    }
}

void DFlash::inject(const float* feat, int64_t pos) {
    if (pos < 0) throw std::runtime_error("DFlash: negative inject position");
    std::vector<float> g((size_t)d_);
    matmul(*fc_, feat, g.data(), 1, has_fc_scale_ ? &fc_scale_ : nullptr);
    rms_norm(g.data(), d_, eps_, enc_norm_.data());
    if (lilicorr_) {
        const size_t slot = (size_t)pos % g_pos_.size();
        std::copy(g.begin(), g.end(), g_ring_.begin() + (std::ptrdiff_t)(slot * (size_t)d_));
        g_pos_[slot] = pos;
    }
    for (auto& L : layers_) {
        std::vector<float> k((size_t)(n_kv_ * hd_)), v((size_t)(n_kv_ * hd_));
        matmul(*L.k, g.data(), k.data(), 1, L.has_k_scale ? &L.k_scale : nullptr);
        matmul(*L.v, g.data(), v.data(), 1, L.has_v_scale ? &L.v_scale : nullptr);
        kv_rope_norm(L, k.data(), pos);
        if ((int64_t)L.K.size() <= pos) L.K.resize((size_t)(pos + 1)), L.V.resize((size_t)(pos + 1));
        L.K[(size_t)pos] = std::move(k), L.V[(size_t)pos] = std::move(v);
    }
}

const float* DFlash::anchor_context(int64_t pos) const {
    if (pos < 0 || g_pos_.empty())
        throw std::runtime_error(std::format("DFlash: anchor context unavailable at position {}", pos));
    const size_t slot = (size_t)pos % g_pos_.size();
    if (g_pos_[slot] != pos)
        throw std::runtime_error(std::format("DFlash: anchor context missing for position {}", pos));
    return g_ring_.data() + slot * (size_t)d_;
}

// x[t][c] <- sum over tap of (dyn[t][g + G*(tap + 2*side)] + base[c + d*(tap + 2*side)]) * x[t - tap][c], g = c / group
void DFlash::conv(std::vector<float>& x, const std::vector<float>& dyn, const std::vector<float>& base, int side,
                  int n) const {
    const int64_t G = d_ / group_, P = 2 * block_kernel_ * G;
    std::vector<float> out(x.size(), 0.0f);
    for (int t = 0; t < n; t++)
        for (int64_t tap = 0; tap < std::min<int64_t>(block_kernel_, n); tap++) {
            if (t - tap < 0) continue;
            for (int64_t c = 0; c < d_; c++) {
                const float w = dyn[t * P + c / group_ + G * (tap + block_kernel_ * side)] +
                                base[c + d_ * (tap + block_kernel_ * side)];
                out[t * d_ + c] += w * x[(t - tap) * d_ + c];
            }
        }
    x = std::move(out);
}

// Scores and value rows of one (token, head): the context [max(0, p - n_swa + 1), pos), then the whole block
// (not causal)
void DFlash::gather_scores(const AttnIn& in, int t, int64_t hh, std::vector<double>& s,
                           std::vector<const float*>& vs) const {
    const int64_t kvd = n_kv_ * hd_, qd = n_head_ * hd_;
    const float scale = 1.0f / std::sqrt((float)hd_);
    const int64_t kvh = hh / (n_head_ / n_kv_), p = in.pos + t;
    const int64_t c0 = n_swa_ > 0 ? std::max<int64_t>(0, p - n_swa_ + 1) : 0;
    const float* qh = in.q.data() + t * qd + hh * hd_;
    auto add = [&](const float* kc, const float* vc) {
        double dot = 0;
        for (int64_t i = 0; i < hd_; i++) dot += (double)qh[i] * kc[i];
        s.push_back(dot * scale), vs.push_back(vc);
    };
    for (int64_t c = c0; c < in.pos; c++)
        add(in.L.K[(size_t)c].data() + kvh * hd_, in.L.V[(size_t)c].data() + kvh * hd_);
    for (int u = 0; u < in.n; u++) {
        if (n_swa_ > 0 && p - (in.pos + u) >= n_swa_) continue;
        add(in.k.data() + u * kvd + kvh * hd_, in.v.data() + u * kvd + kvh * hd_);
    }
}

std::vector<float> DFlash::attend(const Layer& L, const std::vector<float>& q, const std::vector<float>& k,
                                  const std::vector<float>& v, int64_t pos, int n) const {
    const int64_t qd = n_head_ * hd_;
    const AttnIn in{L, q, k, v, pos, n};
    const bool has_sinks = !L.attn_sinks.empty();
    std::vector<float> o((size_t)(n * qd));
    cpu::parallel_for(static_cast<int64_t>(n) * n_head_, [&](int64_t idx) {
        const int t = static_cast<int>(idx / n_head_);
        const int64_t hh = idx % n_head_;
        std::vector<double> s;
        std::vector<const float*> vs;
        gather_scores(in, t, hh, s, vs);
        double mx = *std::max_element(s.begin(), s.end());
        double sum = 0;
        if (has_sinks) {
            const double sk = (double)L.attn_sinks[(size_t)hh];
            mx = std::max(mx, sk);
            sum = std::exp(sk - mx);
        }
        for (auto& e : s) sum += (e = std::exp(e - mx));
        float* oh = o.data() + t * qd + hh * hd_;
        for (int64_t i = 0; i < hd_; i++) {
            double acc = 0;
            for (size_t c = 0; c < s.size(); c++) acc += s[c] * vs[c][i];
            oh[i] = (float)(acc / sum);
        }
    });
    return o;
}

// Attention half of a layer: x += conv_out(attn(conv_in(norm(x))))
void DFlash::layer_attention(Layer& L, std::vector<float>& x, int64_t pos, int n) const {
    const int64_t qd = n_head_ * hd_, kvd = n_kv_ * hd_, P = 2 * block_kernel_ * (d_ / group_);
    std::vector<float> h = x;
    for (int t = 0; t < n; t++) rms_norm(h.data() + t * d_, d_, eps_, L.attn_norm_w.data());
    std::vector<float> dyn((size_t)(n * P));
    matmul(*L.attn_conv_proj, h.data(), dyn.data(), n);
    conv(h, dyn, L.attn_base, 0, n);
    std::vector<float> q((size_t)(n * qd)), k((size_t)(n * kvd)), v((size_t)(n * kvd));
    matmul(*L.q, h.data(), q.data(), n, L.has_q_scale ? &L.q_scale : nullptr);
    matmul(*L.k, h.data(), k.data(), n, L.has_k_scale ? &L.k_scale : nullptr);
    matmul(*L.v, h.data(), v.data(), n, L.has_v_scale ? &L.v_scale : nullptr);
    for (int t = 0; t < n; t++) {
        for (int64_t hh = 0; hh < n_head_; hh++) {
            rms_norm(q.data() + t * qd + hh * hd_, hd_, eps_, L.q_norm_w.data());
            draft_rope(q.data() + t * qd + hh * hd_, hd_, pos + t, rope_base_);
        }
        kv_rope_norm(L, k.data() + t * kvd, pos + t);
    }
    const std::vector<float> o = attend(L, q, k, v, pos, n);
    std::vector<float> a((size_t)(n * d_));
    matmul(*L.o, o.data(), a.data(), n, L.has_o_scale ? &L.o_scale : nullptr);
    conv(a, dyn, L.attn_base, 1, n);
    for (int64_t i = 0; i < n * d_; i++) x[(size_t)i] += a[(size_t)i];  // ffn_inp
}

// Feed-forward half of a layer: x += conv_out(down(silu(gate) * up)) of the conv_in-filtered norm(x)
void DFlash::layer_ffn(const Layer& L, std::vector<float>& x, int n) const {
    const int64_t P = 2 * block_kernel_ * (d_ / group_);
    std::vector<float> f = x;
    for (int t = 0; t < n; t++) rms_norm(f.data() + t * d_, d_, eps_, L.ffn_norm_w.data());
    std::vector<float> dynf((size_t)(n * P));
    matmul(*L.ffn_conv_proj, f.data(), dynf.data(), n);
    conv(f, dynf, L.ffn_base, 0, n);
    std::vector<float> gt((size_t)(n * ff_)), up((size_t)(n * ff_)), y((size_t)(n * d_));
    matmul(*L.gate, f.data(), gt.data(), n, L.has_gate_scale ? &L.gate_scale : nullptr);
    matmul(*L.up, f.data(), up.data(), n, L.has_up_scale ? &L.up_scale : nullptr);
    for (int64_t i = 0; i < n * ff_; i++) gt[(size_t)i] = silu(gt[(size_t)i]) * up[(size_t)i];
    matmul(*L.down, gt.data(), y.data(), n, L.has_down_scale ? &L.down_scale : nullptr);
    conv(y, dynf, L.ffn_base, 1, n);
    for (int64_t i = 0; i < n * d_; i++) x[(size_t)i] += y[(size_t)i];
}

std::vector<int32_t> DFlash::draft(int32_t last, int64_t pos, int n) {
    if (lilicorr_ && n != block_size_)
        throw std::runtime_error(std::format("DFlash: LiLiCorr requires block size {}, got {}", block_size_, n));
    for (const auto& L : layers_)
        if ((int64_t)L.K.size() < pos) throw std::runtime_error("DFlash: context not fed up to the position");
    std::vector<float> x((size_t)(n * d_));
    for (int t = 0; t < n; t++) embed(t == 0 ? last : mask_token_, x.data() + t * d_);
    for (auto& L : layers_) {
        layer_attention(L, x, pos, n);
        layer_ffn(L, x, n);
    }
    for (int t = 0; t < n; t++) rms_norm(x.data() + t * d_, d_, eps_, out_norm_.data());
    // The head only for the mask positions 1 ... n - 1
    const int64_t V = (int64_t)target_.lm_head()->dims[1];
    std::vector<float> logits((size_t)((n - 1) * V));
    matmul(*target_.lm_head(), x.data() + d_, logits.data(), n - 1);
    if (lilicorr_) return lilicorr_->select(logits.data(), x.data() + d_, anchor_context(pos - 1));
    std::vector<float> gate((size_t)((n - 1) * rank_));
    matmul(*sel_hidden_, x.data() + d_, gate.data(), n - 1);
    return select(last, logits.data(), gate.data(), n);
}

void DFlash::embed(int32_t token, float* out) const {
    const auto& emb = *target_.embedding_table();
    if (token < 0 || static_cast<uint64_t>(token) >= emb.dims[1])
        throw std::out_of_range("DFlash: token out of embedding bounds");
    const GgmlTypeInfo* ti = ggml_type_info(emb.type);
    const size_t row_bytes = static_cast<size_t>(d_ / ti->block_elems) * ti->block_bytes;
    dequantize_row(emb.type, emb.data + static_cast<size_t>(token) * row_bytes, out, d_);
}

std::vector<int32_t> DFlash::select_lilicorr(const float* logits, const float* pass_hidden, const float* anchor_ctx,
                                             std::vector<float>* probs, LiLiCorrLattice* lattice) const {
    if (!lilicorr_) throw std::runtime_error("DFlash: select_lilicorr called on a non-LiLiCorr drafter");
    return lilicorr_->select(logits, pass_hidden, anchor_ctx, probs, lattice);
}

namespace {

// Top-k in one pass (like partial_sort with ties going to the smaller index, only without sorting all V):
// indices ascend, so on a tie the earlier insertion wins; the list is sorted descending.
std::vector<int32_t> top_k_candidates(const float* lg, int64_t V, int64_t top_k) {
    std::vector<int32_t> cand;
    cand.reserve((size_t)top_k + 1);
    for (int64_t c = 0; c < V; c++) {
        if ((int64_t)cand.size() == top_k && !(lg[c] > lg[cand.back()])) continue;
        auto at =
            std::upper_bound(cand.begin(), cand.end(), (int32_t)c, [&](int32_t a, int32_t b) { return lg[a] > lg[b]; });
        cand.insert(at, (int32_t)c);
        if ((int64_t)cand.size() > top_k) cand.pop_back();
    }
    return cand;
}

float greedy_top_prob(const std::vector<double>& sc, double best_s) {
    double z = 0.0;
    for (double v : sc) z += std::exp(v - best_s);
    return (float)(1.0 / z);
}

int argmax_index(const std::vector<double>& sc) {
    int best = 0;
    for (size_t i = 1; i < sc.size(); i++)
        if (sc[i] > sc[(size_t)best]) best = (int)i;
    return best;
}

std::vector<float> selector_row(const TensorInfo& t, int64_t r, int64_t rank) {
    if (r < 0 || static_cast<uint64_t>(r) >= t.dims[1]) throw std::out_of_range("DFlash: selector token out of bounds");
    std::vector<float> out(static_cast<size_t>(rank));
    const GgmlTypeInfo* ti = ggml_type_info(t.type);
    const size_t row_bytes = static_cast<size_t>(rank / ti->block_elems) * ti->block_bytes;
    dequantize_row(t.type, t.data + static_cast<size_t>(r) * row_bytes, out.data(), rank);
    return out;
}

}  // namespace

std::vector<int32_t> DFlash::select(int32_t last, const float* logits, const float* gate, int n,
                                    std::vector<float>* probs, const PickFn& pick) const {
    if (lilicorr_) throw std::runtime_error("DFlash: select called on a LiLiCorr drafter; use select_lilicorr");
    if (probs) probs->clear();
    const int64_t V = (int64_t)target_.lm_head()->dims[1];
    // Selector: top-k per position, score(p -> s) = logit(s) + sum over r of next[s]_r * prev[p]_r * gate_r; walk
    // greedily unless a sampled picker callback is provided
    std::vector<int32_t> out, prev_cand{last};
    std::vector<double> sc;
    std::vector<float> sc_f32;
    int prev_k = 0;
    for (int i = 1; i < n; i++) {
        std::vector<float> clean_row;
        const float* lg = nan_free_row(logits + (i - 1) * V, V, clean_row, i - 1);
        const std::vector<int32_t> cand = top_k_candidates(lg, V, top_k_);
        const size_t k = cand.size();
        sc.resize(k);
        sc_f32.resize(k);
        const auto pr = selector_row(*sel_prev_, prev_cand[(size_t)prev_k], rank_);
        const float* gi = gate + (i - 1) * rank_;
        for (size_t kk = 0; kk < k; kk++) {
            const auto nx = selector_row(*sel_next_, cand[kk], rank_);
            double s = lg[cand[kk]];
            for (int64_t r = 0; r < rank_; r++) s += (double)nx[(size_t)r] * pr[(size_t)r] * gi[r];
            sc[kk] = s;
            sc_f32[kk] = (float)s;
        }
        int best = 0;
        bool stop = false;
        if (pick) {
            const int r = pick(cand, sc_f32);
            stop = r < 0;
            best = std::clamp(stop ? (-r - 1) : r, 0, static_cast<int>(k) - 1);
        } else {
            best = argmax_index(sc);
            if (probs) probs->push_back(greedy_top_prob(sc, sc[(size_t)best]));
        }
        out.push_back(cand[(size_t)best]);
        if (stop) break;
        prev_cand = cand, prev_k = best;
    }
    return out;
}

}  // namespace tona::ref
