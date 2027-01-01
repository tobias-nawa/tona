// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/ministral3/ref/ref_ministral3.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "base/env.h"
#include "models/kv_row_ref.h"
#include "models/ref/ref_ops.h"

namespace tona::ref {

namespace {

std::vector<float> mv(const TensorInfo& w, const std::vector<float>& x) {
    std::vector<float> y((size_t)w.dims[1], 0.0f);
    matvec(w, x.data(), y.data());
    return y;
}

std::vector<float> rmsn(std::vector<float> x, const TensorInfo& w, float eps) {
    const std::vector<float> wt = dequant(w, 0, (int64_t)x.size());
    rms_norm(x.data(), (int64_t)x.size(), eps, wt.data());
    return x;
}

}  // namespace

namespace {
// TONA_REF_KV8: unset or 0 off, k8v4 the K8V4 row, any other value the int8 row
std::optional<kv8::RowFormat> row_from_env() {
    if (!env::flag("TONA_REF_KV8")) return std::nullopt;
    const char* e = env::text("TONA_REF_KV8");
    if (std::strcmp(e, "int4") == 0)
        throw std::invalid_argument("TONA_REF_KV8=int4 is not a Ministral format; allowed values: 1, int8, k8v4");
    return std::strcmp(e, "k8v4") == 0 ? kv8::kK8V4 : kv8::kInt8;
}
}  // namespace

Mistral3Oracle::Mistral3Oracle(const Mistral3Model& m) : Mistral3Oracle(m, row_from_env()) {}

Mistral3Oracle::Mistral3Oracle(const Mistral3Model& m, std::optional<kv8::RowFormat> row)
    : m_(m), h_(m.hp()), inv_freq_(h_.yarn_inv_freqs()), kv_row_(row) {
    if (kv_row_ && h_.head_dim % kv8::kGroup != 0)
        throw std::invalid_argument("the quantized KV cache needs a head size that is a multiple of 32");
    reset();
}

void Mistral3Oracle::reset() {
    pos_ = 0;
    kc_.assign(h_.n_layer, {});
    vc_.assign(h_.n_layer, {});
}

// NORM (interleaved) RoPE: pairs (2i, 2i+1) rotated by pos * inv_freq_[i], plus optional Llama-4 query scale.
void Mistral3Oracle::apply_rope_norm(float* v, uint32_t n_heads, int64_t pos, float q_scale) const {
    const uint32_t half = h_.n_rot / 2;
    for (uint32_t h = 0; h < n_heads; ++h) {
        float* p = v + (size_t)h * h_.head_dim;
        for (uint32_t i = 0; i < half; ++i) {
            const double ang = (double)pos * inv_freq_[i];
            const float c = (float)std::cos(ang) * q_scale;
            const float s = (float)std::sin(ang) * q_scale;
            const size_t idx = (size_t)i * 2;
            const float x0 = p[idx], x1 = p[idx + 1];
            p[idx] = x0 * c - x1 * s;
            p[idx + 1] = x0 * s + x1 * c;
        }
        if (q_scale != 1.0f) {
            for (uint32_t d = h_.n_rot; d < h_.head_dim; ++d) p[d] *= q_scale;
        }
    }
}

std::vector<float> Mistral3Oracle::attention(uint32_t l, const std::vector<float>& x) {
    const Mistral3Layer& L = m_.layers()[l];
    std::vector<float> q = mv(*L.attn_q, x);
    std::vector<float> k = mv(*L.attn_k, x);
    std::vector<float> v = mv(*L.attn_v, x);
    apply_rope_norm(q.data(), h_.n_head, pos_, h_.llama4_attn_scale(pos_));
    apply_rope_norm(k.data(), h_.n_head_kv, pos_, 1.0f);
    if (kv_row_) kv8::round_trip_row(k.data(), v.data(), (int)h_.n_head_kv, (int)h_.head_dim, *kv_row_);

    kc_[l].insert(kc_[l].end(), k.begin(), k.end());
    vc_[l].insert(vc_[l].end(), v.begin(), v.end());

    std::vector<int64_t> cells((size_t)pos_ + 1);
    for (int64_t t = 0; t <= pos_; ++t) cells[(size_t)t] = t;
    const AttendShape shape{h_.n_head, h_.n_head_kv, h_.head_dim};
    const std::vector<float> ctx = attend_cells(shape, q.data(), kc_[l], vc_[l], cells);
    return mv(*L.attn_output, ctx);
}

std::vector<float> Mistral3Oracle::ffn(uint32_t l, const std::vector<float>& x) const {
    const Mistral3Layer& L = m_.layers()[l];
    return swiglu_expert(*L.ffn_gate, *L.ffn_up, *L.ffn_down, x.data(), 0);
}

std::vector<float> Mistral3Oracle::step(int32_t token, Trace* trace) {
    if (token < 0 || static_cast<uint64_t>(token) >= h_.vocab)
        throw std::runtime_error("ref::step: token outside the vocabulary");
    return step_from(dequant(*m_.tok_embd(), token, h_.d), trace);
}

std::vector<float> Mistral3Oracle::step_image_row(const float* row, int width, Trace* trace) {
    if (!row || width != static_cast<int>(h_.d))
        throw std::invalid_argument("ref::step_image_row: embedding row width mismatch");
    return step_from(std::vector<float>(row, row + h_.d), trace);
}

std::vector<float> Mistral3Oracle::step_from(std::vector<float> x, Trace* trace) {
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        const Mistral3Layer& L = m_.layers()[l];
        if (trace && l > 0 && l - 1 < trace->forced_residual.size()) x = trace->forced_residual[l - 1];
        const std::vector<float> ao = attention(l, rmsn(x, *L.attn_norm, h_.rms_eps));
        const float fault =
            fault_on() && l == (uint32_t)env::integer("TONA_REF_FAULT_LAYER", -1)
                ? std::strtof(env::text("TONA_REF_FAULT_SCALE") ? env::text("TONA_REF_FAULT_SCALE") : "1", nullptr)
                : 1.0f;
        for (uint32_t i = 0; i < h_.d; ++i) x[i] += ao[i] * fault;
        if (trace) trace->residual_mid.push_back(x);
        const std::vector<float> fo = ffn(l, rmsn(x, *L.ffn_norm, h_.rms_eps));
        for (uint32_t i = 0; i < h_.d; ++i) x[i] += fo[i];
        if (trace) trace->residual.push_back(x);
    }
    ++pos_;
    return mv(*m_.output(), rmsn(x, *m_.output_norm(), h_.rms_eps));
}

void register_ministral3() {
    register_oracle(ArchId::Mistral3,
                    [](const ModelBase& m) { return std::make_unique<Mistral3Oracle>(model_as<Mistral3Model>(m)); });
}

}  // namespace tona::ref
