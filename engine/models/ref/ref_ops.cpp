// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/ref/ref_ops.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>

#include "base/env.h"
#include "cpu/team_pool.h"
#include "gguf/quant.h"
#include "models/rope_yarn.h"

namespace tona::ref {

std::vector<float> dequant(const TensorInfo& t, int64_t row, int64_t n) {
    if (row < 0 || (t.dims.size() == 1 && row > 0) || (t.dims.size() >= 2 && static_cast<uint64_t>(row) >= t.dims[1]))
        throw std::runtime_error("ref::dequant: row outside tensor bounds");
    std::vector<float> out(n);
    dequantize_rows(t.type, t.data, row, 1, n, out.data());
    return out;
}

std::vector<float> dequant_all(const TensorInfo& t) {
    std::vector<float> out(t.elements());
    const auto k = (int64_t)t.dims[0];
    dequantize_rows(t.type, t.data, 0, (int64_t)out.size() / k, k, out.data());
    return out;
}

// TONA_REF_Q8ACT=1: the input vector is rounded the way the GPU decode kernels round it (blocks of 32, scale
// max|x| / 127, round to nearest), to tell the oracle's precision from the kernels' activation rounding
static std::vector<float> q8_rounded(const float* x, int64_t n) {
    std::vector<float> r(x, x + n);
    for (int64_t b = 0; b + 32 <= n; b += 32) {
        float amax = 0;
        for (int i = 0; i < 32; i++) amax = std::max(amax, std::fabs(x[b + i]));
        const float d = amax / 127.0f;
        for (int i = 0; i < 32; i++) r[b + i] = d > 0 ? std::nearbyint(x[b + i] / d) * d : 0.0f;
    }
    return r;
}

// TONA_REF_Q8ACT=ggml: the input rounded as llama.cpp's CPU dot products take it: blocks of 256 as ggml's Q8_K
// (scale -max/127 on the signed value of the largest magnitude) for the 256-element weight types, blocks of 32 as Q8_0
// (scale max|x| / 127 rounded to F16) for the others; for the block-wise comparison against llama.cpp
static std::vector<float> q8_ggml_rounded(const float* x, int64_t n, int64_t block) {
    std::vector<float> r(x, x + n);
    for (int64_t b = 0; b + block <= n; b += block) {
        float amax = 0, signed_max = 0;
        for (int64_t i = 0; i < block; i++)
            if (std::fabs(x[b + i]) > amax) amax = std::fabs(x[b + i]), signed_max = x[b + i];
        const float d = block == 256 ? signed_max / -127.0f : round_f16(amax / 127.0f);
        const float id = d != 0.0f ? (block == 256 ? -127.0f / signed_max : 1.0f / d) : 0.0f;
        for (int64_t i = 0; i < block; i++) {
            const float q = block == 256 ? std::min(127.0f, std::nearbyint(id * x[b + i])) : std::round(x[b + i] * id);
            r[b + i] = d != 0.0f ? q * (block == 256 ? 1.0f / id : d) : 0.0f;
        }
    }
    return r;
}

bool ggml_emulation() {
    static const bool on = env::text("TONA_REF_Q8ACT") && !std::strcmp(env::text("TONA_REF_Q8ACT"), "ggml");
    return on;
}

namespace {
// Read by matvec on the calling thread only; tona-check --noise flips it between two oracles that step in turn
bool& g_q8act_state() {
    static bool on = env::flag("TONA_REF_Q8ACT");
    return on;
}
}  // namespace

void set_q8_act(bool on) { g_q8act_state() = on; }

namespace {
bool& g_q8kv_state() {
    static bool on = env::flag("TONA_REF_Q8KV");
    return on;
}
RouteTape g_tape;
}  // namespace
void set_q8_kv(bool on) { g_q8kv_state() = on; }
RouteTape& route_tape() { return g_tape; }

namespace {
bool g_fault = false;
}  // namespace
void set_fault(bool on) { g_fault = on; }
bool fault_on() { return g_fault; }
void apply_fault(uint32_t l, std::vector<float>& y) {
    if (!g_fault || (int64_t)l != env::integer("TONA_REF_FAULT_LAYER", -1)) return;
    const char* sc = env::text("TONA_REF_FAULT_SCALE");
    for (float& v : y) v *= sc ? std::strtof(sc, nullptr) : 1.0f;
}

void matvec(const TensorInfo& w, const float* x, float* y, int64_t expert) {
    const int64_t in = (int64_t)w.dims[0], out = (int64_t)w.dims[1];
    const bool q8act = g_q8act_state();
    const bool q8ggml = ggml_emulation();
    const GgmlTypeInfo* ti = ggml_type_info(w.type);
    std::vector<float> xr;
    if (q8ggml && w.type == 30) {
        xr.assign(x, x + in);
        for (auto& v : xr) v = round_bf16(v);
        x = xr.data();
    } else if (q8act && w.type != 0 && w.type != 1 && w.type != 30 /* F32, F16, BF16: float path */)
        xr = q8ggml ? q8_ggml_rounded(x, in, ti->block_elems == 256 ? 256 : 32) : q8_rounded(x, in), x = xr.data();
    const int64_t row_bytes = in / ti->block_elems * ti->block_bytes;
    const uint8_t* base = w.data + expert * out * row_bytes;
    if (out <= 0) return;
    const int nt = static_cast<int>(std::min<int64_t>(cpu::default_threads(), out));
    cpu::TeamPool::instance().run(nt, [&](cpu::Team& team) {
        std::vector<float> row(static_cast<size_t>(in));
        team.blocks(out, [&](int64_t o) {
            dequantize_rows(w.type, base, o, 1, in, row.data());
            double acc = 0;
            for (int64_t i = 0; i < in; i++) acc += (double)row[i] * x[i];
            y[o] = (float)acc;
        });
    });
}

void rms_norm(float* x, int64_t n, float eps, const float* w) {
    double ss = 0;
    for (int64_t i = 0; i < n; i++) ss += (double)x[i] * x[i];
    const float scale = 1.0f / std::sqrt((float)(ss / n) + eps);
    for (int64_t i = 0; i < n; i++) x[i] = x[i] * scale * (w ? w[i] : 1.0f);
}

// For plain text tokens IMRoPE with sections [11, 11, 10] is exactly this (research/06 section 5). The YaRN table
// scales the frequency per pair and cos/sin by mscale.
void rope(float* x, int64_t n_rot, int64_t pos, float base) {
    const int64_t half = n_rot / 2;
    const tona::rope::YarnTable& yarn = tona::rope::yarn_active(base, (int)n_rot);
    for (int64_t i = 0; i < half; i++) {
        const auto [c, s] = tona::rope::pair_cos_sin(yarn, n_rot, pos, base, i);
        const double x0 = x[i], x1 = x[i + half];
        x[i] = (float)(x0 * c - x1 * s);
        x[i + half] = (float)(x0 * s + x1 * c);
    }
}

void deltanet_recurrence(const DeltaNetInputs& in, float* state, float* o) {
    const int64_t S = in.head_dim, nk = in.k_heads;
    const float qscale = 1.0f / std::sqrt((float)S);
    for (int64_t j = 0; j < in.v_heads; j++) {
        const float beta = sigmoid(in.beta[j]);
        const float alpha = std::exp(softplus(in.alpha[j] + in.dt_bias[j]) * in.a[j]);
        const float* kj = in.k + (j % nk) * S;  // GGUF: V head j uses K head j mod nk
        const float* qj = in.q + (j % nk) * S;
        const float* vj = in.v + j * S;
        float* st = state + j * S * S;  // st[vi * S + ki]
        for (int64_t i = 0; i < S * S; i++) st[i] *= alpha;
        for (int64_t vi = 0; vi < S; vi++) {
            float* row = st + vi * S;
            double sk = 0;
            for (int64_t ki = 0; ki < S; ki++) sk += (double)row[ki] * kj[ki];
            const float dlt = (vj[vi] - (float)sk) * beta;
            double ov = 0;
            for (int64_t ki = 0; ki < S; ki++) {
                row[ki] += kj[ki] * dlt;
                ov += (double)row[ki] * qj[ki];
            }
            o[j * S + vi] = (float)ov * qscale;
        }
        // RMSNorm per head, weight used directly (not 1+w), then the output gate
        rms_norm(&o[j * S], S, in.eps, in.norm_w);
        for (int64_t vi = 0; vi < S; vi++) {
            const float z = in.z[j * S + vi];
            o[j * S + vi] *= in.out_gate == OutGate::Silu ? silu(z) : sigmoid(z);
        }
    }
}

std::vector<float> attend_cells(const AttendShape& s, const float* q, const std::vector<float>& Kf,
                                const std::vector<float>& Vf, const std::vector<int64_t>& cells) {
    // TONA_REF_Q8KV=1: K and V as the GPU's int8 cache holds them (blocks of 32), see TONA_REF_Q8ACT
    const bool q8kv = g_q8kv_state();
    const std::vector<float> Kq = q8kv ? q8_rounded(Kf.data(), (int64_t)Kf.size()) : std::vector<float>();
    const std::vector<float> Vq = q8kv ? q8_rounded(Vf.data(), (int64_t)Vf.size()) : std::vector<float>();
    const std::vector<float>& K = q8kv ? Kq : Kf;
    const std::vector<float>& V = q8kv ? Vq : Vf;
    const int64_t hd = s.head_dim, nh = s.n_head, nkv = s.n_head_kv;
    std::vector<float> o(nh * hd, 0.0f);
    const float scale = 1.0f / std::sqrt((float)hd);
    std::vector<double> sc(cells.size());
    for (int64_t hh = 0; hh < nh; hh++) {
        const int64_t kvh = hh / (nh / nkv);
        double mx = -INFINITY;
        for (size_t c = 0; c < cells.size(); c++) {
            const float* kc = &K[(cells[c] * nkv + kvh) * hd];
            double dot = 0;
            for (int64_t i = 0; i < hd; i++) dot += (double)q[hh * hd + i] * kc[i];
            sc[c] = dot * scale;
            mx = std::max(mx, sc[c]);
        }
        double sum = 0;
        for (auto& v : sc) sum += (v = std::exp(v - mx));
        for (size_t c = 0; c < cells.size(); c++) {
            const float* vc = &V[(cells[c] * nkv + kvh) * hd];
            const float p = (float)(sc[c] / sum);
            for (int64_t i = 0; i < hd; i++) o[hh * hd + i] += p * vc[i];
        }
    }
    return o;
}

Routing route_softmax_topk(const std::vector<float>& logits, int64_t n_used) {
    const int64_t E = (int64_t)logits.size();
    const float mx = *std::max_element(logits.begin(), logits.end());
    double sum = 0;
    std::vector<float> p(E);
    for (int64_t e = 0; e < E; e++) sum += (p[e] = std::exp(logits[e] - mx));
    for (auto& v : p) v = (float)(v / sum);
    std::vector<int> idx(E);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + n_used, idx.end(),
                      [&](int a, int b) { return p[a] > p[b] || (p[a] == p[b] && a < b); });
    idx.resize(n_used);
    if (g_tape.mode == RouteTape::Mode::Record) g_tape.sets.push_back(idx);
    if (g_tape.mode == RouteTape::Mode::Replay && g_tape.next < g_tape.sets.size()) {
        std::vector<int> own = idx, forced = g_tape.sets[g_tape.next++];
        std::sort(own.begin(), own.end()), std::sort(forced.begin(), forced.end());
        g_tape.visits++, g_tape.flips += own != forced;
        idx = g_tape.sets[g_tape.next - 1];
    }
    double wsum = 0;
    for (int e : idx) wsum += p[e];
    Routing r;
    r.experts = idx;
    for (int e : idx) r.weights.push_back((float)(p[e] / wsum));
    return r;
}

std::vector<float> swiglu_expert(const TensorInfo& gate, const TensorInfo& up, const TensorInfo& down, const float* x,
                                 int64_t expert) {
    const int64_t ff = (int64_t)gate.dims[1], d = (int64_t)down.dims[1];
    std::vector<float> g(ff), u(ff), out(d);
    matvec(gate, x, g.data(), expert);
    matvec(up, x, u.data(), expert);
    for (int64_t i = 0; i < ff; i++) g[i] = silu(g[i]) * u[i];
    matvec(down, g.data(), out.data(), expert);
    return out;
}

// Round to the nearest even E4M3 (finite, no NaN) for 0 <= v <= 448: the spacing is 2^-9 below 2^-6, else 2^(e-3)
float e4m3_round(float v) {
    if (!(v > 0.0f)) return 0.0f;
    const int e = std::max(-6, (int)std::floor(std::log2(v)));
    const float step = std::ldexp(1.0f, e - 3);
    return std::min(448.0f, std::nearbyint(v / step) * step);
}

void nvfp4_round(float* x, int64_t n) {
    for (int64_t b = 0; b + 16 <= n; b += 16) {
        float amax = 0;
        for (int i = 0; i < 16; i++) amax = std::max(amax, std::fabs(x[b + i]));
        const float scale = e4m3_round(std::min(448.0f, std::max(amax / 6.0f, 0x1p-9f)));
        for (int i = 0; i < 16; i++) {
            const float a = std::min(std::fabs(x[b + i] / scale), 6.0f);
            const float step = a < 2.0f ? 0.5f : a < 4.0f ? 1.0f : 2.0f;
            x[b + i] = std::copysign(std::nearbyint(a / step) * step, x[b + i]) * scale;
        }
    }
}

void check_deltanet_conv(int64_t conv) {
    if (conv < 2) throw std::invalid_argument("ref::deltanet: conv kernel must be at least 2");
}

}  // namespace tona::ref
