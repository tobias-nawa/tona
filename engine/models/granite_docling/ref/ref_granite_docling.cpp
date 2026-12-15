// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/granite_docling/ref/ref_granite_docling.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "models/ref/ref_ops.h"

namespace tona::ref {

namespace {

struct GraniteDoclingSnapshot final : public Snapshot {
    int64_t pos = 0;
    std::vector<std::vector<float>> kc, vc;
};

std::vector<float> mv(const TensorInfo& w, const std::vector<float>& x) {
    std::vector<float> y(static_cast<size_t>(w.dims[1]), 0.0f);
    matvec(w, x.data(), y.data());
    return y;
}

std::vector<float> rmsn(std::vector<float> x, const TensorInfo& w, float eps) {
    const std::vector<float> wt = dequant(w, 0, static_cast<int64_t>(x.size()));
    rms_norm(x.data(), static_cast<int64_t>(x.size()), eps, wt.data());
    return x;
}

std::vector<double> build_inv_freq(uint32_t n_rot, float rope_base) {
    const uint32_t half = n_rot / 2;
    std::vector<double> inv(half, 1.0);
    for (uint32_t i = 0; i < half; ++i)
        inv[i] =
            1.0 / std::pow(static_cast<double>(rope_base), 2.0 * static_cast<double>(i) / static_cast<double>(n_rot));
    return inv;
}

std::vector<std::vector<float>> embed_prefill_tokens(const GraniteDoclingModel& m, const GraniteDoclingHparams& h,
                                                     const std::vector<int32_t>& tokens,
                                                     const GraniteDoclingVisionOutput* vision,
                                                     std::vector<int64_t>& img_slot) {
    const size_t seq = tokens.size();
    std::vector<std::vector<float>> states(seq, std::vector<float>(h.d, 0.0f));
    img_slot.assign(seq, -1);
    uint32_t img_cursor = 0;
    for (size_t s = 0; s < seq; ++s) {
        if (vision && tokens[s] == h.image_token_id) {
            if (img_cursor >= vision->n_tokens)
                throw std::runtime_error("GraniteDoclingOracle: more image tokens than vision features");
            const float* feat = &vision->image_features[static_cast<size_t>(img_cursor) * h.d];
            for (uint32_t i = 0; i < h.d; ++i) states[s][i] = feat[i] * h.embedding_multiplier;
            img_slot[s] = img_cursor++;
        } else {
            if (tokens[s] < 0 || static_cast<uint64_t>(tokens[s]) >= h.vocab)
                throw std::runtime_error("ref::step: token outside the vocabulary");
            const std::vector<float> emb = dequant(*m.tok_embd(), tokens[s], h.d);
            for (uint32_t i = 0; i < h.d; ++i) states[s][i] = emb[i] * h.embedding_multiplier;
        }
    }
    if (vision && img_cursor != vision->n_tokens)
        throw std::runtime_error("GraniteDoclingOracle: image token count does not match vision features");
    return states;
}

}  // namespace

GraniteDoclingOracle::GraniteDoclingOracle(const GraniteDoclingModel& m)
    : m_(m), h_(m.hp()), inv_freq_(build_inv_freq(h_.n_rot, h_.rope_base)) {
    reset();
}

void GraniteDoclingOracle::reset() {
    pos_ = 0;
    kc_.assign(h_.n_layer, {});
    vc_.assign(h_.n_layer, {});
}

std::unique_ptr<Snapshot> GraniteDoclingOracle::snapshot() const {
    auto s = std::make_unique<GraniteDoclingSnapshot>();
    s->pos = pos_;
    s->kc = kc_;
    s->vc = vc_;
    return s;
}

void GraniteDoclingOracle::restore(const Snapshot& snap) {
    const auto* s = dynamic_cast<const GraniteDoclingSnapshot*>(&snap);
    if (!s) throw std::invalid_argument("GraniteDoclingOracle: incompatible snapshot");
    pos_ = s->pos;
    kc_ = s->kc;
    vc_ = s->vc;
}

// NeoX split-half 1D RoPE: pairs (i, i + half) matching upstream rotate_half.
void GraniteDoclingOracle::apply_rope_neox(float* v, uint32_t n_heads, int64_t pos) const {
    const uint32_t half = h_.n_rot / 2;
    for (uint32_t h = 0; h < n_heads; ++h) {
        float* p = v + static_cast<size_t>(h) * h_.head_dim;
        for (uint32_t i = 0; i < half; ++i) {
            const double ang = static_cast<double>(pos) * inv_freq_[i];
            const double c = std::cos(ang);
            const double s = std::sin(ang);
            const double x0 = p[i];
            const double x1 = p[i + half];
            p[i] = static_cast<float>(x0 * c - x1 * s);
            p[i + half] = static_cast<float>(x0 * s + x1 * c);
        }
    }
}

std::vector<float> GraniteDoclingOracle::attend_scaled(uint32_t l, const float* q, int64_t max_pos) const {
    const uint32_t nh = h_.n_head;
    const uint32_t nkv = h_.n_head_kv;
    const uint32_t hd = h_.head_dim;
    const uint32_t group = nh / nkv;
    const double scale = static_cast<double>(h_.attention_multiplier);
    const size_t n_cells = static_cast<size_t>(max_pos) + 1;
    std::vector<float> out(static_cast<size_t>(nh) * hd, 0.0f);
    std::vector<double> scores(n_cells, 0.0);
    for (uint32_t hh = 0; hh < nh; ++hh) {
        const uint32_t kvh = hh / group;
        const float* qh = q + static_cast<size_t>(hh) * hd;
        double mx = -std::numeric_limits<double>::infinity();
        for (size_t t = 0; t < n_cells; ++t) {
            const float* kc = &kc_[l][(t * nkv + kvh) * hd];
            double dot = 0.0;
            for (uint32_t i = 0; i < hd; ++i) dot += static_cast<double>(qh[i]) * kc[i];
            scores[t] = dot * scale;
            mx = std::max(mx, scores[t]);
        }
        double sum = 0.0;
        for (double& sc : scores) sum += (sc = std::exp(sc - mx));
        float* oh = &out[static_cast<size_t>(hh) * hd];
        for (size_t t = 0; t < n_cells; ++t) {
            const float wt = static_cast<float>(scores[t] / sum);
            const float* vc = &vc_[l][(t * nkv + kvh) * hd];
            for (uint32_t i = 0; i < hd; ++i) oh[i] += wt * vc[i];
        }
    }
    return out;
}

std::vector<float> GraniteDoclingOracle::attention(uint32_t l, const std::vector<float>& x, int64_t pos) {
    const GraniteDoclingLayer& L = m_.layers()[l];
    std::vector<float> q = mv(*L.attn_q, x);
    std::vector<float> k = mv(*L.attn_k, x);
    const std::vector<float> v = mv(*L.attn_v, x);
    apply_rope_neox(q.data(), h_.n_head, pos);
    apply_rope_neox(k.data(), h_.n_head_kv, pos);
    kc_[l].insert(kc_[l].end(), k.begin(), k.end());
    vc_[l].insert(vc_[l].end(), v.begin(), v.end());
    const std::vector<float> ctx = attend_scaled(l, q.data(), pos);
    return mv(*L.attn_output, ctx);
}

std::vector<float> GraniteDoclingOracle::ffn(uint32_t l, const std::vector<float>& x) const {
    const GraniteDoclingLayer& L = m_.layers()[l];
    return swiglu_expert(*L.ffn_gate, *L.ffn_up, *L.ffn_down, x.data(), 0);
}

std::vector<float> GraniteDoclingOracle::final_logits(const std::vector<float>& x) const {
    std::vector<float> logits = mv(*m_.output(), rmsn(x, *m_.output_norm(), h_.rms_eps));
    const float inv_scale = 1.0f / h_.logits_scaling;
    for (float& v : logits) v *= inv_scale;
    return logits;
}

std::vector<float> GraniteDoclingOracle::step(int32_t token, Trace* trace) {
    if (token < 0 || static_cast<uint64_t>(token) >= h_.vocab)
        throw std::runtime_error("ref::step: token outside the vocabulary");
    const std::vector<float> emb = dequant(*m_.tok_embd(), token, h_.d);
    return step_embed(emb.data(), {}, trace);
}

std::vector<float> GraniteDoclingOracle::step_embed(const float* raw_embed, const std::vector<const float*>& deepstack,
                                                    Trace* trace) {
    if (!raw_embed) throw std::invalid_argument("GraniteDoclingOracle: null raw_embed");
    std::vector<float> x(h_.d, 0.0f);
    for (uint32_t i = 0; i < h_.d; ++i) x[i] = raw_embed[i] * h_.embedding_multiplier;
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        const GraniteDoclingLayer& L = m_.layers()[l];
        const std::vector<float> ao = attention(l, rmsn(x, *L.attn_norm, h_.rms_eps), pos_);
        for (uint32_t i = 0; i < h_.d; ++i) x[i] += ao[i] * h_.residual_multiplier;
        const std::vector<float> fo = ffn(l, rmsn(x, *L.ffn_norm, h_.rms_eps));
        for (uint32_t i = 0; i < h_.d; ++i) x[i] += fo[i] * h_.residual_multiplier;
        if (l < deepstack.size() && deepstack[l] != nullptr) {
            for (uint32_t i = 0; i < h_.d; ++i) x[i] += deepstack[l][i];
        }
        if (trace) trace->residual.push_back(x);
    }
    ++pos_;
    return final_logits(x);
}

std::vector<float> GraniteDoclingOracle::prefill_batch(const std::vector<int32_t>& tokens,
                                                       const GraniteDoclingVisionOutput* vision, Trace* trace) {
    if (tokens.empty()) throw std::invalid_argument("GraniteDoclingOracle: empty prefill sequence");
    std::vector<int64_t> img_slot;
    std::vector<std::vector<float>> states = embed_prefill_tokens(m_, h_, tokens, vision, img_slot);
    const size_t seq = tokens.size();
    const int64_t base_pos = pos_;
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        const GraniteDoclingLayer& L = m_.layers()[l];
        std::vector<std::vector<float>> qs(seq);
        for (size_t s = 0; s < seq; ++s) {
            const std::vector<float> xn = rmsn(states[s], *L.attn_norm, h_.rms_eps);
            qs[s] = mv(*L.attn_q, xn);
            std::vector<float> k = mv(*L.attn_k, xn);
            const std::vector<float> v = mv(*L.attn_v, xn);
            const int64_t p = base_pos + static_cast<int64_t>(s);
            apply_rope_neox(qs[s].data(), h_.n_head, p);
            apply_rope_neox(k.data(), h_.n_head_kv, p);
            kc_[l].insert(kc_[l].end(), k.begin(), k.end());
            vc_[l].insert(vc_[l].end(), v.begin(), v.end());
        }
        for (size_t s = 0; s < seq; ++s) {
            const int64_t p = base_pos + static_cast<int64_t>(s);
            const std::vector<float> ao = mv(*L.attn_output, attend_scaled(l, qs[s].data(), p));
            for (uint32_t i = 0; i < h_.d; ++i) states[s][i] += ao[i] * h_.residual_multiplier;
            const std::vector<float> fo = ffn(l, rmsn(states[s], *L.ffn_norm, h_.rms_eps));
            for (uint32_t i = 0; i < h_.d; ++i) states[s][i] += fo[i] * h_.residual_multiplier;
            if (vision && img_slot[s] >= 0 && l < vision->deepstack.size()) {
                const float* ds = &vision->deepstack[l][static_cast<size_t>(img_slot[s]) * h_.d];
                for (uint32_t i = 0; i < h_.d; ++i) states[s][i] += ds[i];
            }
        }
        if (trace) trace->residual.push_back(states.back());
    }
    pos_ += static_cast<int64_t>(seq);
    return final_logits(states.back());
}

void register_granite_docling() {
    register_oracle(ArchId::GraniteDocling, [](const ModelBase& m) {
        return std::make_unique<GraniteDoclingOracle>(model_as<GraniteDoclingModel>(m));
    });
}

}  // namespace tona::ref
