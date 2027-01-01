// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/inkling/ref/ref_inkling2_loop.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <stdexcept>

#include "base/env.h"
#include "models/kv_int8.h"
#include "models/kv_row_ref.h"

namespace tona::ref {

namespace {

// TONA_REF_F16KV: the CUDA forward keeps K and V in F16
void round_kv_f16(std::vector<float>& k, std::vector<float>& v) {
    static const bool on = env::flag("TONA_REF_F16KV");
    if (!on) return;
    for (auto* vec : {&k, &v})
        for (auto& x : *vec) x = round_f16(x);
}

// TONA_REF_JITTER=eps: sensitivity probe, relative noise of the size of one float rounding on the embedding row
void jitter(std::vector<float>& row, int32_t token) {
    static const double eps = env::number("TONA_REF_JITTER", 0.0);
    if (eps <= 0.0) return;
    uint32_t s = 2463534242u ^ (uint32_t)token;
    for (auto& x : row) {
        s ^= s << 13, s ^= s >> 17, s ^= s << 5;
        x *= (float)(1.0 + eps * ((double)s / 4294967296.0 - 0.5));
    }
}

}  // namespace

namespace {
// TONA_REF_KV8: unset or 0 off, int4 or k8v4 a packed row, anything else the int8 row
bool packed_row_from_env(kv8::RowFormat& f) {
    const char* e = env::text("TONA_REF_KV8");
    if (e && std::strcmp(e, "int4") == 0) return f = kv8::kInt4, true;
    if (e && std::strcmp(e, "k8v4") == 0) return f = kv8::kK8V4, true;
    return false;
}
}  // namespace

Inkling2Oracle::Inkling2Oracle(const Inkling2LoopModel& m) : Inkling2Oracle(m, env::flag("TONA_REF_KV8")) {
    kv8::RowFormat f;
    if (packed_row_from_env(f)) row_ = f;
}

Inkling2Oracle::Inkling2Oracle(const Inkling2LoopModel& m, kv8::RowFormat row) : Inkling2Oracle(m, true) { row_ = row; }

Inkling2Oracle::Inkling2Oracle(const Inkling2LoopModel& m, bool kv8) : m_(m), h_(m.hp()), kv8_(kv8) {
    if (kv8_ && h_.head_dim % kv8::kGroup != 0)
        throw std::invalid_argument("the int8 KV cache needs a head size that is a multiple of 32");
    reset();
}

void Inkling2Oracle::round_global_kv(Vec& k, Vec& v) const {
    kv8::round_trip_row(k.data(), v.data(), (int)h_.n_head_kv, (int)h_.head_dim, row_);
}

void Inkling2Oracle::reset() {
    pos_ = 0;
    const size_t hist = (size_t)(h_.conv - 1);
    const size_t kv = (size_t)h_.n_head_kv * h_.head_dim, d = h_.d;
    slots_.assign(h_.n_visits(), {});
    for (Slot& s : slots_) {
        s.hist_k.assign(hist * kv, 0.0f);
        s.hist_v.assign(hist * kv, 0.0f);
        s.hist_o.assign(hist * d, 0.0f);
        s.hist_f.assign(hist * d, 0.0f);
    }
}

const std::vector<float>& Inkling2Oracle::weights(const TensorInfo& t) {
    auto it = cache_.find(&t);
    if (it == cache_.end()) it = cache_.emplace(&t, dequant_all(t)).first;
    return it->second;
}

std::vector<float> Inkling2Oracle::mv(const TensorInfo& w, const Vec& x) const {
    Vec y(w.dims[1]);
    matvec(w, x.data(), y.data());
    return y;
}

std::vector<float> Inkling2Oracle::control(uint32_t ip, int c, const Vec& cur, const std::vector<Vec>& messages) {
    const Inkling2Loop& L = m_.layers()[ip].loop;
    return controller({L.down[c], L.gain[c], L.forget[c]}, cur, messages[c]);
}

// The inputs of Q, K and V (SWA layers: the same one without messages): depth mix, controller, input norms
std::array<std::vector<float>, 3> Inkling2Oracle::attention_inputs(uint32_t ip, const Vec& cur,
                                                                   const std::vector<Vec>& blocks,
                                                                   const std::vector<Vec>* messages) {
    const Inkling2Layer& L = m_.layers()[ip];
    const int64_t d = h_.d;
    std::array<Vec, 3> in = {cur, cur, cur};
    if (L.attn_res_query) {
        const int64_t nq = L.local ? 1 : 3;
        const auto mixed = depth_mix(blocks, cur, weights(*L.attn_res_query), nq);
        for (int j = 0; j < 3; j++) in[j] = mixed[L.local ? 0 : j];
    }
    if (messages)
        for (int j = 0; j < 3; j++) in[j] = control(ip, j, in[j], *messages);
    const float eps = h_.rms_eps;
    if (L.local) {
        const Vec& w = weights(*L.attn_norm);
        for (int j = 0; j < 3; j++) {
            if (!messages && j > 0) {
                in[j] = in[0];
                continue;
            }
            rms_norm(in[j].data(), d, eps, w.data());
        }
    } else {
        const TensorInfo* norms[3] = {L.q_inp_norm, L.k_inp_norm, L.v_inp_norm};
        for (int j = 0; j < 3; j++) rms_norm(in[j].data(), d, eps, weights(*norms[j]).data());
    }
    return in;
}

// Q, K and R are L2-clipped (Q and R with a per-channel scale), V is RMS-normed; the full-attention layers scale Q and
// R with tau
void Inkling2Oracle::clip_qkvr(const Inkling2Layer& L, Vec& q, Vec& k, Vec& v, Vec& r) {
    const int64_t nh = h_.n_head, nkv = h_.n_head_kv, hd = h_.head_dim;
    const Vec& qc = weights(*L.q_clip);
    const Vec& rc = weights(*L.rel_clip);
    for (int64_t h = 0; h < nh; h++) clip_row(&q[h * hd], hd, &qc[h * hd], h_.qk_clip);
    for (int64_t h = 0; h < nkv; h++) {
        clip_row(&k[h * hd], hd, nullptr, h_.qk_clip);
        rms_norm(&v[h * hd], hd, h_.rms_eps);
    }
    for (int64_t h = 0; h < nh; h++) clip_row(&r[h * h_.rel], h_.rel, &rc[h * h_.rel], h_.rel_clip);
    if (L.local) return;
    for (auto& x : q) x *= tau_;
    for (auto& x : r) x *= tau_;
}

// bias[dist][h] = rel_bias[dist] . R[h]
std::vector<float> Inkling2Oracle::bias_table(const Inkling2Layer& L, const Vec& r) {
    const int64_t nh = h_.n_head;
    const Vec& rb = weights(*L.rel_bias);
    Vec bias((size_t)h_.rel_extent * nh);
    for (int64_t dist = 0; dist < (int64_t)h_.rel_extent; dist++)
        for (int64_t h = 0; h < nh; h++) {
            float acc = 0.0f;
            for (int64_t i = 0; i < (int64_t)h_.rel; i++) acc += rb[dist * h_.rel + i] * r[h * h_.rel + i];
            bias[dist * nh + h] = acc;
        }
    return bias;
}

// Attention with the K and V convolutions, clipped Q, K, R, bias and sink, output gate and output convolution
std::vector<float> Inkling2Oracle::attention(uint32_t slot, uint32_t ip, const std::array<Vec, 3>& in) {
    const Inkling2Layer& L = m_.layers()[ip];
    Slot& S = slots_[slot];
    const int64_t nh = h_.n_head, nkv = h_.n_head_kv, hd = h_.head_dim, taps = h_.conv;
    Vec q = mv(*L.q, in[0]), r = mv(*L.rel, in[0]), sink = mv(*L.sink, in[0]);
    Vec kd, vd;
    if (!L.local) kd = mv(*L.k_conv_proj, in[1]), vd = mv(*L.v_conv_proj, in[2]);
    Vec k = short_conv(S.hist_k, taps, mv(*L.k, in[1]), weights(*L.k_conv).data(), L.local ? nullptr : kd.data(), nkv);
    Vec v = short_conv(S.hist_v, taps, mv(*L.v, in[2]), weights(*L.v_conv).data(), L.local ? nullptr : vd.data(), nkv);
    clip_qkvr(L, q, k, v, r);
    if (trace_)
        for (const auto& [name, vec] : {std::pair{"Qcur", &q}, {"Kcur", &k}, {"Vcur", &v}, {"Rcur", &r}})
            trace_->note(name, slot, *vec);
    const bool emu = ggml_emulation();
    if (emu)
        for (auto* vec : {&q, &k, &v})
            for (auto& x : *vec) x = round_f16(x);  // llama.cpp's flash attention takes Q, and keeps K and V, in F16
    if (!emu) round_kv_f16(k, v);
    if (kv8_ && !L.local) round_global_kv(k, v);  // the rings of the local layers stay F16 on the GPU
    S.k.insert(S.k.end(), k.begin(), k.end());
    S.v.insert(S.v.end(), v.begin(), v.end());

    const Vec bias = bias_table(L, r);
    const int64_t first = L.local ? std::max<int64_t>(0, pos_ - (int64_t)h_.window + 1) : 0;
    Vec o = attend_rel({nh, nkv, hd, (int64_t)h_.rel_extent, first, pos_, emu}, q.data(), S.k, S.v, bias.data(),
                       sink.data());
    const Vec g = mv(*L.gate, in[0]);
    for (size_t i = 0; i < o.size(); i++) o[i] *= sigmoid(g[i]);
    Vec out = short_conv(S.hist_o, taps, mv(*L.o, o), weights(*L.post_conv).data(), nullptr, 0);
    if (trace_) trace_->note("attn_out", slot, out);
    return out;
}

std::vector<float> Inkling2Oracle::moe(uint32_t ip, const Vec& x, Trace* trace) {
    const Inkling2Layer& L = m_.layers()[ip];
    const MoeWeights& w = L.moe;
    const Vec logits = mv(*w.router, x);
    Routing route = route_sigmoid_eps(logits, weights(*w.router_bias).data(), h_.n_used, 1e-20f, h_.expert_scale);
    if (trace) {
        const float* bias = weights(*w.router_bias).data();
        std::vector<float> key(logits.size());
        for (size_t e = 0; e < key.size(); e++) key[e] = sigmoid(logits[e]) + bias[e];
        std::vector<float> sorted = key;
        std::partial_sort(sorted.begin(), sorted.begin() + h_.n_used + 1, sorted.end(), std::greater<float>());
        trace->router_margin.push_back(sorted[h_.n_used - 1] - sorted[h_.n_used]);
        trace->router_key.push_back(std::move(key));
    }
    if (trace && trace->experts.size() < trace->forced_experts.size()) {
        trace->routed_experts.push_back(route.experts);
        route = route_forced(logits, trace->forced_experts[trace->experts.size()], 1e-20f, h_.expert_scale);
    }
    const int64_t ff = h_.expert_ff, d = h_.d;
    Vec out(d, 0.0f), gu(2 * ff), act(ff), y(d);
    for (size_t i = 0; i < route.experts.size(); i++) {
        matvec(*w.gate_exps, x.data(), gu.data(), route.experts[i]);
        for (int64_t j = 0; j < ff; j++) act[j] = situ(gu[j], gu[ff + j], h_.situ_gate, h_.situ_up);
        matvec(*w.down_exps, act.data(), y.data(), route.experts[i]);
        for (int64_t j = 0; j < d; j++) out[j] += route.weights[i] * y[j];
    }
    if (trace) trace->experts.push_back(route.experts);
    if (fault_on() && (int64_t)ip == env::integer("TONA_REF_FAULT_LAYER", -1))  // test-only, see ref_ops.h
        for (float& v : out) v *= (float)env::number("TONA_REF_FAULT_SCALE", 1.0);
    return out;
}

// One visit: depth mix and attention, the residual rule of the blocks, depth mix and MoE
std::vector<float> Inkling2Oracle::layer(uint32_t slot, uint32_t ip, const Vec& cur, std::vector<Vec>& blocks,
                                         const std::vector<Vec>* messages) {
    const Inkling2Layer& L = m_.layers()[ip];
    const auto in = attention_inputs(ip, cur, blocks, messages);
    Vec x = attention(slot, ip, in);
    if (ip % h_.res_block == 0) {
        blocks.push_back(cur);  // a new residual stream starts: the attention output stands alone
    } else {
        for (size_t i = 0; i < x.size(); i++) x[i] += cur[i];
    }
    const Vec ffn_inp = x;
    if (trace_) trace_->note("ffn_inp", slot, ffn_inp);
    Vec y = depth_mix(blocks, x, weights(*L.ffn_res_query), 1)[0];
    if (messages) y = control(ip, 3, y, *messages);
    rms_norm(y.data(), h_.d, h_.rms_eps, weights(*L.ffn_norm).data());
    Vec f = moe(ip, y, trace_);
    f = short_conv(slots_[slot].hist_f, h_.conv, f, weights(*L.ffn_post_conv).data(), nullptr, 0);
    if (trace_) trace_->note("ffn_out", slot, f);
    for (size_t i = 0; i < f.size(); i++) f[i] += ffn_inp[i];
    if (trace_) trace_->residual.push_back(f), trace_->note("l_out", slot, f);
    return f;
}

std::vector<float> Inkling2Oracle::step(int32_t token, Trace* trace) {
    if (token < 0 || token >= (int32_t)h_.vocab_real)
        throw std::runtime_error("ref::step: token outside the vocabulary");
    Vec cur = dequant(*m_.tok_embd(), token, h_.d);
    jitter(cur, token);
    rms_norm(cur.data(), h_.d, h_.rms_eps, weights(*m_.tok_embd_norm()).data());
    return step_from(std::move(cur), trace);
}

std::vector<float> Inkling2Oracle::step_image_row(const float* row, int width, Trace* trace) {
    if (!row || width != static_cast<int>(h_.d))
        throw std::invalid_argument("ref::step_image_row: embedding row width mismatch");
    // Image rows bypass tok_embd_norm (llama.cpp src/models/inkling2.cpp:284-287).
    return step_from(Vec(row, row + h_.d), trace);
}

std::vector<float> Inkling2Oracle::step_from(Vec cur, Trace* trace) {
    trace_ = trace;
    tau_ = 1.0f + h_.log_alpha * std::log(std::max(1.0f, (float)(pos_ + 1) / (float)h_.log_floor));

    std::vector<Vec> blocks;
    const uint32_t start = h_.loop_start, end = h_.loop_end, n_core = end - start;
    // Runs one visit and records what it did (the pushed block is seen in the block list, not assumed)
    auto visit = [&](uint32_t ip, uint32_t slot, uint32_t pass, const std::vector<Vec>* msgs, bool starts) {
        const size_t before = blocks.size();
        cur = layer(slot, ip, cur, blocks, msgs);
        if (trace) trace->visits.push_back({ip, slot, pass, msgs != nullptr, starts, blocks.size() > before});
    };
    for (uint32_t il = 0; il < start; il++) visit(il, il, 0, nullptr, false);
    const Vec prelude = cur;
    const std::vector<Vec> prelude_blocks = blocks;
    for (uint32_t pass = 0; pass < h_.loop_count; pass++) {
        std::vector<Vec> bank, messages;
        Vec bank_out;
        if (pass > 0) {
            bank.assign(blocks.begin() + (int64_t)prelude_blocks.size() + 1, blocks.end());
            bank_out = cur;
            cur = prelude;
            blocks = prelude_blocks;
        }
        for (uint32_t ip = start; ip < end; ip++) {
            const uint32_t slot = pass == 0 ? ip : h_.n_layer + (pass - 1) * n_core + (ip - start);
            if (pass == 0) {
                visit(ip, slot, 0, nullptr, false);
                continue;
            }
            messages = depth_mix(bank, bank_out, weights(*m_.layers()[ip].loop.msg_query), 4);
            visit(ip, slot, pass, &messages, ip == start);
        }
    }
    for (uint32_t il = end; il < h_.n_layer; il++) visit(il, il, 0, nullptr, false);

    Vec x = depth_mix(blocks, cur, weights(*m_.output_res_query()), 1)[0];
    rms_norm(x.data(), h_.d, h_.rms_eps, weights(*m_.output_norm()).data());
    if (trace_) trace_->note("result_norm", 0, x);
    Vec logits(h_.vocab);
    matvec(*m_.output(), x.data(), logits.data());
    // The rows beyond the tokenizer's vocabulary are never read: -inf keeps the padded width of the backend's logits
    const float cap = h_.final_softcap;
    for (uint32_t i = 0; i < h_.vocab; i++) {
        if (i >= h_.vocab_real)
            logits[i] = -INFINITY;
        else if (cap != 0.0f)
            logits[i] = cap * std::tanh(logits[i] / cap);
    }
    pos_++;
    trace_ = nullptr;
    return logits;
}

void register_inkling() {
    register_oracle(ArchId::Inkling2Loop, [](const ModelBase& m) {
        return std::make_unique<Inkling2Oracle>(model_as<Inkling2LoopModel>(m));
    });
}

}  // namespace tona::ref
