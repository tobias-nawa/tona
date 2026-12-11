// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/kolibri1/ref/ref_kolibri1.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include "models/kolibri1/ref/ref_kolibri1_select.h"
#include "models/ref/ref_ops.h"

namespace tona::ref {

namespace {

void norm_with(std::vector<float>& x, const TensorInfo& w, float eps) {
    rms_norm(x.data(), (int64_t)x.size(), eps, dequant_all(w).data());
}

// Per-head RMSNorm of [n_head x head_dim] with one weight vector of head_dim
void norm_heads(std::vector<float>& x, int64_t head_dim, const TensorInfo& w, float eps) {
    const std::vector<float> wt = dequant_all(w);
    for (int64_t h = 0; h < (int64_t)x.size() / head_dim; h++) rms_norm(&x[h * head_dim], head_dim, eps, wt.data());
}

// NeoX RoPE over all n dims in double. ref::rope reads a YaRN table of 32 pairs (the 64 rotated dims of the Coder), so
// it cannot rotate 128 dims: the tail would read past the table
void rope_neox(float* x, int64_t n, int64_t pos, float base) {
    const int64_t half = n / 2;
    for (int64_t i = 0; i < half; i++) {
        const double theta = (double)pos * std::pow((double)base, -2.0 * (double)i / (double)n);
        const double c = std::cos(theta), s = std::sin(theta), x0 = x[i], x1 = x[i + half];
        x[i] = (float)(x0 * c - x1 * s);
        x[i + half] = (float)(x0 * s + x1 * c);
    }
}

}  // namespace

Kolibri1Oracle::Kolibri1Oracle(const Kolibri1Model& m) : m_(m), h_(m.hp()) { reset(); }

void Kolibri1Oracle::reset() {
    pos_ = 0;
    kv_k_.assign(h_.n_layer, {});
    kv_v_.assign(h_.n_layer, {});
    pool_.clear();
}

// The indexed layers: select the keys of the source layer's cache for this query, round K and V of the selected ones to
// NVFP4, attend. The routing queries are the first group of query heads (the heads of KV head 0), rounded too.
std::vector<float> Kolibri1Oracle::sparse_attention(uint32_t l, const std::vector<float>& q) {
    const int64_t hd = h_.head_dim, nkv = h_.n_head_kv, n = pos_ + 1;
    const std::vector<float>& K = kv_k_[h_.kv_source[l]];
    const std::vector<float>& V = kv_v_[h_.kv_source[l]];
    std::vector<float> q_route(q.begin(), q.begin() + 12 * hd);
    nvfp4_round(q_route.data(), (int64_t)q_route.size());
    std::vector<float> k0(n * hd);
    for (int64_t j = 0; j < n; j++) std::copy_n(&K[j * nkv * hd], hd, &k0[j * hd]);
    if (h_.is_pool_source[l]) pool_ = select_pool(h_, q_route.data(), k0, n);
    const std::vector<uint8_t> sel = select_keys(h_, q_route.data(), k0, n, pool_);
    std::vector<float> Ks, Vs;
    int64_t m = 0;
    for (int64_t j = 0; j < n; j++) {
        if (!sel[j]) continue;
        Ks.insert(Ks.end(), K.begin() + j * nkv * hd, K.begin() + (j + 1) * nkv * hd);
        Vs.insert(Vs.end(), V.begin() + j * nkv * hd, V.begin() + (j + 1) * nkv * hd);
        m++;
    }
    nvfp4_round(Ks.data(), (int64_t)Ks.size());
    nvfp4_round(Vs.data(), (int64_t)Vs.size());
    std::vector<int64_t> cells(m);
    std::iota(cells.begin(), cells.end(), 0);
    return attend_cells({(int64_t)h_.n_head, nkv, hd}, q.data(), Ks, Vs, cells);
}

std::vector<float> Kolibri1Oracle::attention(uint32_t l, const std::vector<float>& x) {
    const Kolibri1Layer& L = m_.layers()[l];
    const int64_t hd = h_.head_dim, nh = h_.n_head, nkv = h_.n_head_kv;
    std::vector<float> q(nh * hd);
    matvec(*L.attn.q, x.data(), q.data());
    norm_heads(q, hd, *L.attn.q_norm, h_.rms_eps);
    const bool window = h_.is_window[l];
    if (h_.owns_kv(l)) {
        std::vector<float> k(nkv * hd), v(nkv * hd);
        matvec(*L.attn.k, x.data(), k.data());
        matvec(*L.attn.v, x.data(), v.data());
        norm_heads(k, hd, *L.attn.k_norm, h_.rms_eps);
        if (window)
            for (int64_t h = 0; h < nkv; h++) rope_neox(&k[h * hd], hd, pos_, h_.rope_base);
        kv_k_[l].insert(kv_k_[l].end(), k.begin(), k.end());
        kv_v_[l].insert(kv_v_[l].end(), v.begin(), v.end());
    }
    std::vector<float> o;
    if (window) {
        for (int64_t h = 0; h < nh; h++) rope_neox(&q[h * hd], hd, pos_, h_.rope_base);
        std::vector<int64_t> cells;
        for (int64_t c = std::max<int64_t>(0, pos_ - (int64_t)h_.window + 1); c <= pos_; c++) cells.push_back(c);
        o = attend_cells({nh, nkv, hd}, q.data(), kv_k_[l], kv_v_[l], cells);
    } else {
        o = sparse_attention(l, q);
    }
    std::vector<float> y(h_.d);
    matvec(*L.attn.o, o.data(), y.data());
    return y;
}

// Sigmoid router: the best n_used of logit + bias (ties to the lower index) are chosen, their weights are the sigmoid
// of the logits without the bias and are not renormalized. The shared expert has no gate.
std::vector<float> Kolibri1Oracle::moe(uint32_t l, const std::vector<float>& x, std::vector<int>* chosen) const {
    const MoeWeights& w = m_.layers()[l].moe;
    std::vector<float> logits(h_.n_expert);
    matvec(*w.router, x.data(), logits.data());
    const std::vector<float> bias = dequant_all(*w.router_bias);
    std::vector<float> key(h_.n_expert);
    for (uint32_t e = 0; e < h_.n_expert; e++) key[e] = logits[e] + bias[e];
    std::vector<int> idx(h_.n_expert);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + h_.n_expert_used, idx.end(),
                      [&](int a, int b) { return key[a] > key[b] || (key[a] == key[b] && a < b); });
    idx.resize(h_.n_expert_used);
    std::vector<float> y(h_.d, 0.0f);
    for (int e : idx) {
        const auto out = swiglu_expert(*w.gate_exps, *w.up_exps, *w.down_exps, x.data(), e);
        const float weight = sigmoid(logits[e]);
        for (size_t j = 0; j < y.size(); j++) y[j] += weight * out[j];
    }
    const auto shared = swiglu_expert(*w.shexp_gate, *w.shexp_up, *w.shexp_down, x.data(), 0);
    for (size_t j = 0; j < y.size(); j++) y[j] += shared[j];
    if (chosen) *chosen = std::move(idx);
    return y;
}

std::vector<float> Kolibri1Oracle::step(int32_t token, Trace* trace) {
    if (token < 0 || token >= (int32_t)h_.vocab) throw std::runtime_error("ref::step: token outside the vocabulary");
    std::vector<float> R = dequant(*m_.tok_embd(), token, h_.d);
    for (uint32_t l = 0; l < h_.n_layer; l++) {
        const Kolibri1Layer& L = m_.layers()[l];
        std::vector<float> xn(R);
        norm_with(xn, *L.attn_norm, h_.rms_eps);
        std::vector<float> y = attention(l, xn);
        norm_with(y, *L.post_attn_norm, h_.rms_eps);
        for (size_t i = 0; i < R.size(); i++) R[i] += y[i];

        xn = R;
        norm_with(xn, *L.ffn_norm, h_.rms_eps);
        std::vector<int> chosen;
        y = h_.is_moe(l) ? moe(l, xn, trace ? &chosen : nullptr)
                         : swiglu_expert(*L.dense_gate, *L.dense_up, *L.dense_down, xn.data(), 0);
        norm_with(y, *L.post_ffn_norm, h_.rms_eps);
        for (size_t i = 0; i < R.size(); i++) R[i] += y[i];
        if (trace) {
            trace->residual.push_back(R);
            if (h_.is_moe(l)) trace->experts.push_back(std::move(chosen));
        }
    }
    std::vector<float> xn(R);
    norm_with(xn, *m_.output_norm(), h_.rms_eps);
    std::vector<float> logits(h_.vocab);
    matvec(*m_.output(), xn.data(), logits.data());
    pos_++;
    return logits;
}

void register_kolibri1() {
    register_oracle(ArchId::Kolibri1,
                    [](const ModelBase& m) { return std::make_unique<Kolibri1Oracle>(model_as<Kolibri1Model>(m)); });
}

}  // namespace tona::ref
