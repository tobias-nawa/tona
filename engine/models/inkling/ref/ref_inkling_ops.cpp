// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/inkling/ref/ref_inkling_ops.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace tona::ref {

void clip_row(float* x, int64_t n, const float* scale, float t) {
    double ss = 0;
    for (int64_t i = 0; i < n; i++) {
        if (scale) x[i] *= scale[i];
        ss += (double)x[i] * x[i];
    }
    const float f = t / std::max((float)std::sqrt(ss), t);
    for (int64_t i = 0; i < n; i++) x[i] *= f;
}

std::vector<std::vector<float>> depth_mix(const std::vector<std::vector<float>>& blocks, const std::vector<float>& cur,
                                          const std::vector<float>& queries, int64_t n_queries) {
    const int64_t d = (int64_t)cur.size();
    std::vector<std::vector<float>> states;  // newest block first, cur last, as the graph stacks them
    for (size_t i = blocks.size(); i-- > 0;) states.push_back(blocks[i]);
    states.push_back(cur);
    for (auto& s : states) rms_norm(s.data(), d, 1e-6f);
    const float scale = 1.0f / std::sqrt((float)d);
    std::vector<std::vector<float>> out(n_queries, std::vector<float>(d, 0.0f));
    for (int64_t q = 0; q < n_queries; q++) {
        std::vector<float> p(states.size());
        for (size_t s = 0; s < states.size(); s++) {
            double dot = 0;
            for (int64_t i = 0; i < d; i++) dot += (double)states[s][i] * queries[q * d + i];
            p[s] = (float)dot * scale;
        }
        const float mx = *std::max_element(p.begin(), p.end());
        double sum = 0;
        for (auto& v : p) sum += (v = std::exp(v - mx));
        for (size_t s = 0; s < states.size(); s++) {
            const float w = (float)(p[s] / sum);
            for (int64_t i = 0; i < d; i++) out[q][i] += w * states[s][i];
        }
    }
    return out;
}

std::vector<float> short_conv(std::vector<float>& hist, int64_t taps, const std::vector<float>& x, const float* w,
                              const float* dynamic, int64_t n_heads) {
    const int64_t ch = (int64_t)x.size();
    auto input = [&](int64_t i, int64_t c) { return i < taps - 1 ? hist[i * ch + c] : x[c]; };  // i = 0: oldest
    std::vector<float> out(ch);
    for (int64_t c = 0; c < ch; c++) {
        float acc = 0.0f;
        for (int64_t i = 0; i < taps; i++) acc += input(i, c) * w[c * taps + i];
        out[c] = acc;
    }
    if (dynamic) {
        const int64_t per_head = ch / n_heads;
        for (int64_t lag = 0; lag < taps; lag++)
            for (int64_t c = 0; c < ch; c++) out[c] += input(taps - 1 - lag, c) * dynamic[(c / per_head) * taps + lag];
    }
    const float f = 1.0f / std::sqrt((float)((dynamic ? 2 : 1) * taps + 1));
    for (int64_t c = 0; c < ch; c++) out[c] = (x[c] + out[c]) * f;
    hist.erase(hist.begin(), hist.begin() + ch);
    hist.insert(hist.end(), x.begin(), x.end());
    return out;
}

std::vector<float> controller(const Controller& c, const std::vector<float>& cur, const std::vector<float>& message) {
    const int64_t d = (int64_t)cur.size(), rank = (int64_t)c.down->dims[1];
    std::vector<float> in(2 * d);
    std::copy(cur.begin(), cur.end(), in.begin());
    std::copy(message.begin(), message.end(), in.begin() + d);
    rms_norm(in.data(), d, 1e-6f);
    rms_norm(in.data() + d, d, 1e-6f);
    std::vector<float> gate(rank), gain(d), forget(d);
    matvec(*c.down, in.data(), gate.data());
    matvec(*c.gain, gate.data(), gain.data());
    matvec(*c.forget, gate.data(), forget.data());
    std::vector<float> out(d);
    for (int64_t i = 0; i < d; i++) out[i] = (cur[i] - std::tanh(forget[i]) * cur[i]) + std::tanh(gain[i]) * message[i];
    return out;
}

float situ(float g, float u, float beta, float lb) {
    const float act = beta * std::tanh(g / beta) * sigmoid(g);
    return act * (lb > 0.0f ? lb * std::tanh(u / lb) : u);
}

Routing route_sigmoid_eps(const std::vector<float>& logits, const float* bias, int64_t n_used, float eps, float scale) {
    const int64_t E = (int64_t)logits.size();
    std::vector<float> s(E), key(E);
    for (int64_t e = 0; e < E; e++) key[e] = (s[e] = sigmoid(logits[e])) + (bias ? bias[e] : 0.0f);
    std::vector<int> idx(E);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + n_used, idx.end(),
                      [&](int a, int b) { return key[a] > key[b] || (key[a] == key[b] && a < b); });
    idx.resize(n_used);
    RouteTape& tape = route_tape();
    if (tape.mode == RouteTape::Mode::Record) tape.sets.push_back(idx);
    if (tape.mode == RouteTape::Mode::Replay && tape.next < tape.sets.size()) {
        std::vector<int> own = idx, forced = tape.sets[tape.next++];
        std::sort(own.begin(), own.end()), std::sort(forced.begin(), forced.end());
        tape.visits++, tape.flips += own != forced;
        idx = tape.sets[tape.next - 1];
    }
    float sum = 0.0f;
    for (int e : idx) sum += s[e];
    Routing r;
    r.experts = idx;
    for (int e : idx) r.weights.push_back(s[e] / (sum + eps) * scale);
    return r;
}

Routing route_forced(const std::vector<float>& logits, const std::vector<int>& experts, float eps, float scale) {
    float sum = 0.0f;
    for (int e : experts) sum += sigmoid(logits[e]);
    Routing r;
    r.experts = experts;
    for (int e : experts) r.weights.push_back(sigmoid(logits[e]) / (sum + eps) * scale);
    return r;
}

std::vector<float> attend_rel(const RelAttend& s, const float* q, const std::vector<float>& K,
                              const std::vector<float>& V, const float* bias, const float* sink) {
    const int64_t first = s.first, last = s.last;
    const int64_t hd = s.head_dim, nh = s.n_head, nkv = s.n_head_kv, n = last - first + 1;
    const float scale = 1.0f / std::sqrt((float)hd);
    std::vector<float> o(nh * hd, 0.0f), lg(n + 1);
    for (int64_t h = 0; h < nh; h++) {
        const int64_t kvh = h / (nh / nkv);
        for (int64_t j = 0; j < n; j++) {
            const float* k = &K[((first + j) * nkv + kvh) * hd];
            double dot = 0;
            for (int64_t i = 0; i < hd; i++) dot += (double)q[h * hd + i] * k[i];
            const int64_t dist = last - (first + j);
            const float mask = (dist < s.extent ? bias[dist * nh + h] : 0.0f) - sink[h];
            lg[j] = (float)dot * scale + (s.f16_mask ? round_f16(mask) : mask);
        }
        lg[n] = 0.0f;  // the sink: a key with logit 0 and no value
        const float mx = *std::max_element(lg.begin(), lg.end());
        double sum = 0;
        for (auto& v : lg) sum += (v = std::exp(v - mx));
        for (int64_t j = 0; j < n; j++) {
            const float* v = &V[((first + j) * nkv + kvh) * hd];
            const float p = (float)(lg[j] / sum);
            for (int64_t i = 0; i < hd; i++) o[h * hd + i] += p * v[i];
        }
    }
    return o;
}

}  // namespace tona::ref
