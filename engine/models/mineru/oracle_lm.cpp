// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/mineru/oracle_lm.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "cpu/team_pool.h"
#include "models/mineru/oracle_ops.h"

namespace tona::mineru::ref {

LmOracle::LmOracle(const TextHparams& hp, TextWeights w, int threads, const Kernels& kernels)
    : hp_(hp), w_(std::move(w)), threads_(threads), kern_(kernels) {
    const int half = hp.head_dim / 2;
    inv_freq_.resize(half);
    for (int i = 0; i < half; ++i) {
        inv_freq_[i] = 1.0f / std::pow(hp.rope_base, static_cast<float>(2 * i) / static_cast<float>(hp.head_dim));
    }
    k_.resize(hp.n_layer);
    v_.resize(hp.n_layer);
}

void LmOracle::embed(int32_t token, float* out) const {
    if (token < 0 || token >= hp_.n_vocab) throw std::runtime_error("MinerU: token id outside the vocabulary");
    expand_row(*w_.tok_embd, token, out);
}

namespace {

// Rotates pair (i, i + head_dim / 2) of every head in x [n, heads * head_dim]: pair i takes the time, row or column
// position by the section it falls in (rope.dimension_sections).
void apply_mrope(float* x, int n, int heads, const TextHparams& hp, const std::vector<float>& inv_freq,
                 const Pos3* pos) {
    const int half = hp.head_dim / 2;
    const int s0 = hp.mrope_sections[0], s1 = hp.mrope_sections[0] + hp.mrope_sections[1];
    for (int p = 0; p < n; ++p) {
        for (int i = 0; i < half; ++i) {
            const int comp = i < s0 ? pos[p].t : (i < s1 ? pos[p].h : pos[p].w);
            const float ang = static_cast<float>(comp) * inv_freq[i];
            const float c = std::cos(ang), s = std::sin(ang);
            for (int h = 0; h < heads; ++h) {
                float* v = x + (static_cast<int64_t>(p) * heads + h) * hp.head_dim;
                const float a = v[i], b = v[i + half];
                v[i] = a * c - b * s;
                v[i + half] = b * c + a * s;
            }
        }
    }
}

}  // namespace

void LmOracle::attend(int il, int n) {
    const int hd = hp_.head_dim, group = hp_.n_head / hp_.n_head_kv, kvd = hp_.n_head_kv * hd;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const int base = len_;
    cpu::parallel_for(
        static_cast<int64_t>(n) * hp_.n_head,
        [&](int64_t idx) {
            thread_local std::vector<float> sc;
            const int i = static_cast<int>(idx / hp_.n_head), h = static_cast<int>(idx % hp_.n_head);
            const int kvh = h / group, visible = base + i + 1;
            sc.resize(visible);
            const float* q = q_.data() + static_cast<int64_t>(i) * hp_.n_embd + static_cast<int64_t>(h) * hd;
            float mx = -INFINITY;
            for (int j = 0; j < visible; ++j) {
                const float* k = k_[il].data() + static_cast<int64_t>(j) * kvd + static_cast<int64_t>(kvh) * hd;
                float s = 0.0f;
                for (int c = 0; c < hd; ++c) s += q[c] * k[c];
                sc[j] = s * scale;
                mx = std::max(mx, sc[j]);
            }
            float sum = 0.0f;
            for (int j = 0; j < visible; ++j) sum += (sc[j] = std::exp(sc[j] - mx));
            float* o = att_.data() + static_cast<int64_t>(i) * hp_.n_embd + static_cast<int64_t>(h) * hd;
            std::fill_n(o, hd, 0.0f);
            for (int j = 0; j < visible; ++j) {
                const float wgt = sc[j] / sum;
                const float* v = v_[il].data() + static_cast<int64_t>(j) * kvd + static_cast<int64_t>(kvh) * hd;
                for (int c = 0; c < hd; ++c) o[c] += wgt * v[c];
            }
        },
        threads_);
}

void LmOracle::layer(int il, int n, const Pos3* pos) {
    const TextLayerWeights& l = w_.layers[il];
    const int64_t d = hp_.n_embd, kvd = static_cast<int64_t>(hp_.n_head_kv) * hp_.head_dim;
    rms_norm(x_.data(), n, d, *l.attn_norm, hp_.rms_eps, norm_.data());
    kern_.linear(norm_.data(), n, *l.q, l.q_bias, q_.data(), threads_);
    kern_.linear(norm_.data(), n, *l.k, l.k_bias, kk_.data(), threads_);
    kern_.linear(norm_.data(), n, *l.v, l.v_bias, vv_.data(), threads_);
    apply_mrope(q_.data(), n, hp_.n_head, hp_, inv_freq_, pos);
    apply_mrope(kk_.data(), n, hp_.n_head_kv, hp_, inv_freq_, pos);
    k_[il].resize(static_cast<size_t>(len_ + n) * kvd);
    v_[il].resize(k_[il].size());
    std::copy_n(kk_.data(), static_cast<size_t>(n) * kvd, k_[il].data() + static_cast<size_t>(len_) * kvd);
    std::copy_n(vv_.data(), static_cast<size_t>(n) * kvd, v_[il].data() + static_cast<size_t>(len_) * kvd);
    attend(il, n);
    kern_.linear(att_.data(), n, *l.o, nullptr, proj_.data(), threads_);
    for (size_t i = 0; i < static_cast<size_t>(n * d); ++i) x_[i] += proj_[i];
    rms_norm(x_.data(), n, d, *l.ffn_norm, hp_.rms_eps, norm_.data());
    kern_.linear(norm_.data(), n, *l.gate, nullptr, gate_.data(), threads_);
    kern_.linear(norm_.data(), n, *l.up, nullptr, up_.data(), threads_);
    for (size_t i = 0; i < gate_.size(); ++i) gate_[i] = silu(gate_[i]) * up_[i];
    kern_.linear(gate_.data(), n, *l.down, nullptr, proj_.data(), threads_);
    for (size_t i = 0; i < static_cast<size_t>(n * d); ++i) x_[i] += proj_[i];
}

const std::vector<float>& LmOracle::forward(const float* emb, int n, const Pos3* pos) {
    if (n <= 0) throw std::runtime_error("MinerU: nothing to run");
    if (len_ + n > hp_.n_ctx) throw std::runtime_error("MinerU: the prompt and the answer do not fit the context");
    const int64_t d = hp_.n_embd;
    x_.assign(emb, emb + static_cast<int64_t>(n) * d);
    for (auto* v : {&norm_, &att_, &proj_}) v->resize(static_cast<size_t>(n * d));
    q_.resize(static_cast<size_t>(n * d));
    kk_.resize(static_cast<size_t>(n) * hp_.n_head_kv * hp_.head_dim);
    vv_.resize(kk_.size());
    gate_.resize(static_cast<size_t>(n) * hp_.n_ff);
    up_.resize(gate_.size());
    for (int il = 0; il < hp_.n_layer; ++il) layer(il, n, pos);
    len_ += n;
    rms_norm(x_.data() + static_cast<int64_t>(n - 1) * d, 1, d, *w_.out_norm, hp_.rms_eps, norm_.data());
    logits_.resize(static_cast<size_t>(hp_.n_vocab));
    kern_.linear(norm_.data(), 1, *w_.tok_embd, nullptr, logits_.data(), threads_);
    return logits_;
}

}  // namespace tona::mineru::ref
