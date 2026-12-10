// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CPU reference of the Qwen3 embedder: a sequence at a time, every matrix product through q8.h.
#include <chrono>
#include <cmath>
#include <cstring>

#include "cpu/team_pool.h"
#include "gguf/quant.h"
#include "models/qwen3_embed/embedder.h"
#include "models/qwen3_embed/q8.h"
#include "models/ref/ref_ops.h"

namespace tona::qwen3_embed {

namespace {

const float* f32_of(T t) { return reinterpret_cast<const float*>(t->data); }

// Rows of x [t][width] normalized with the weights w
void norm_rows(float* x, int64_t rows, int64_t width, float eps, const float* w) {
    for (int64_t r = 0; r < rows; r++) ref::rms_norm(x + r * width, width, eps, w);
}

// Per head RMS norm and RoPE of q or k [t][n_heads * head_dim]
void norm_rope(const Dims& dm, const RopeTable& rt, const float* w, float* x, int64_t t, int n_heads) {
    const int hd = (int)dm.head_dim, half = rt.half;
    for (int64_t p = 0; p < t; p++) {
        for (int h = 0; h < n_heads; h++) {
            float* v = x + (p * n_heads + h) * hd;
            ref::rms_norm(v, hd, dm.eps, w);
            for (int i = 0; i < half; i++) {
                const float c = rt.cos[(size_t)p * half + i], s = rt.sin[(size_t)p * half + i];
                const float x0 = v[i], x1 = v[i + half];
                v[i] = x0 * c - x1 * s;
                v[i + half] = x0 * s + x1 * c;
            }
        }
    }
}

// Causal softmax attention of one sequence; out [t][n_head * head_dim]
void attention(const Dims& dm, const float* q, const float* k, const float* v, int64_t t, float* out) {
    const int64_t hd = dm.head_dim, group = dm.n_head / dm.n_head_kv;
    const int64_t qd = dm.q_dim(), kd = dm.kv_dim();
    const float scale = 1.0f / std::sqrt((float)hd);
    cpu::parallel_for_dynamic(t * (int64_t)dm.n_head, 1, [&](int64_t i) {
        const int64_t p = i / dm.n_head;
        const int64_t h = i % dm.n_head, kvh = h / group;
        const float* qv = q + p * qd + h * hd;
        std::vector<float> s((size_t)p + 1);
        float mx = -INFINITY;
        for (int64_t j = 0; j <= p; j++) {
            const float* kv = k + j * kd + kvh * hd;
            float dot = 0.0f;
            for (int64_t c = 0; c < hd; c++) dot += qv[c] * kv[c];
            s[(size_t)j] = dot * scale;
            mx = std::max(mx, s[(size_t)j]);
        }
        float sum = 0.0f;
        for (int64_t j = 0; j <= p; j++) sum += (s[(size_t)j] = std::exp(s[(size_t)j] - mx));
        float* o = out + p * qd + h * hd;
        for (int64_t c = 0; c < hd; c++) o[c] = 0.0f;
        for (int64_t j = 0; j <= p; j++) {
            const float w = s[(size_t)j] / sum, *vv = v + j * kd + kvh * hd;
            for (int64_t c = 0; c < hd; c++) o[c] += w * vv[c];
        }
    });
}

class CpuEmbedder final : public Embedder {
public:
    CpuEmbedder(const Model& m, bool exact_activations)
        : m_(m),
          rope_(make_rope_table((int)m.dims().head_dim, m.dims().rope_base, kMaxSeqTokens)),
          exact_(exact_activations) {}

    std::string backend() const override { return exact_ ? "cpu-f32-activations" : "cpu"; }
    double last_seconds() const override { return seconds_; }

    std::vector<std::vector<float>> embed(const std::vector<std::vector<int32_t>>& seqs) override {
        for (const auto& s : seqs) check_sequence(m_.dims(), s);
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::vector<float>> out;
        out.reserve(seqs.size());
        for (const auto& s : seqs) out.push_back(one(s));
        seconds_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return out;
    }

private:
    // Hidden states h [t][d] after the last layer
    void trunk(const std::vector<int32_t>& seq, std::vector<float>& h) const {
        const Dims& dm = m_.dims();
        const int64_t t = (int64_t)seq.size(), d = dm.d;
        h.resize((size_t)(t * d));
        const int64_t row_bytes = type_row_bytes(8, d);
        for (int64_t i = 0; i < t; i++)
            dequantize_row(8, m_.tok_embd()->data + (int64_t)seq[(size_t)i] * row_bytes, &h[(size_t)(i * d)], d);
        for (const Layer& L : m_.layers()) layer(L, t, h);
    }

    // out (+)= x W^T for rows x [t][k]: through Q8_0 activations as ggml, or (the diagnostic) with F32 activations
    void product(const float* x, int64_t t, int64_t k, const TensorInfo& w, float* out, bool acc) const {
        if (exact_) return matmul_f32_act(x, t, k, w, out, acc);
        Q8Rows a;
        quantize_rows(x, t, k, a);
        matmul_q8(a, w, out, acc);
    }

    void layer(const Layer& L, int64_t t, std::vector<float>& h) const {
        const Dims& dm = m_.dims();
        const int64_t d = dm.d, qd = dm.q_dim(), kd = dm.kv_dim();
        std::vector<float> x(h), q((size_t)(t * qd)), k((size_t)(t * kd)), v((size_t)(t * kd)), o((size_t)(t * qd));
        norm_rows(x.data(), t, d, dm.eps, f32_of(L.attn_norm));
        product(x.data(), t, d, *L.attn.q, q.data(), false);
        product(x.data(), t, d, *L.attn.k, k.data(), false);
        product(x.data(), t, d, *L.attn.v, v.data(), false);
        norm_rope(dm, rope_, f32_of(L.attn.q_norm), q.data(), t, (int)dm.n_head);
        norm_rope(dm, rope_, f32_of(L.attn.k_norm), k.data(), t, (int)dm.n_head_kv);
        attention(dm, q.data(), k.data(), v.data(), t, o.data());
        product(o.data(), t, qd, *L.attn.o, h.data(), true);

        x = h;
        norm_rows(x.data(), t, d, dm.eps, f32_of(L.ffn_norm));
        std::vector<float> g((size_t)(t * dm.ff)), u((size_t)(t * dm.ff));
        product(x.data(), t, d, *L.gate, g.data(), false);
        product(x.data(), t, d, *L.up, u.data(), false);
        for (size_t i = 0; i < g.size(); i++) g[i] = ref::silu(g[i]) * u[i];
        product(g.data(), t, dm.ff, *L.down, h.data(), true);
    }

    std::vector<float> one(const std::vector<int32_t>& seq) const {
        const Dims& dm = m_.dims();
        std::vector<float> h;
        trunk(seq, h);
        std::vector<float> last(h.end() - dm.d, h.end());
        ref::rms_norm(last.data(), dm.d, dm.eps, f32_of(m_.out_norm()));
        double ss = 0;
        for (float x : last) ss += (double)x * x;
        const float inv = ss > 0 ? (float)(1.0 / std::sqrt(ss)) : 0.0f;
        for (float& x : last) x *= inv;
        return last;
    }

    const Model& m_;
    RopeTable rope_;
    bool exact_;
    double seconds_ = 0;
};

}  // namespace

std::unique_ptr<Embedder> make_cpu_embedder(const Model& m, bool exact_activations) {
    return std::make_unique<CpuEmbedder>(m, exact_activations);
}

}  // namespace tona::qwen3_embed
