// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// --layers: the card's own residual after every layer (TONA_TAP_OUT, gpu/mega_tap.h) is the input of the oracle's next
// layer (Trace::forced_residual), so that each layer of the card is compared on the input it had itself, without the
// drift of the layers before it adding up.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/backend.h"
#include "models/ref/ref.h"
#include "models/ref/ref_ops.h"

namespace tona::check {

// The reader of the tap file: one pass of one token per step, int32 {slots, d, nb, pos} and slots x nb x d floats
class TapReader {
public:
    explicit TapReader(const char* path) : fp_(path ? std::fopen(path, "rb") : nullptr) {
        if (!fp_) throw std::runtime_error("--layers needs TONA_TAP_OUT of a backend that writes a tap");
    }
    TapReader(const TapReader&) = delete;
    TapReader& operator=(const TapReader&) = delete;
    ~TapReader() {
        if (fp_) std::fclose(fp_);
    }

    // The slots of the next pass; empty if the card has not written one
    std::vector<std::vector<float>> next() {
        int32_t h[4];
        if (std::fread(h, sizeof h, 1, fp_) != 1) return {};
        std::vector<std::vector<float>> slots((size_t)h[0], std::vector<float>((size_t)h[2] * (size_t)h[1]));
        for (auto& s : slots)
            if (std::fread(s.data(), sizeof(float), s.size(), fp_) != s.size()) return {};
        for (auto& s : slots) s.resize((size_t)h[1]);  // the first token
        return slots;
    }

private:
    std::FILE* fp_;
};

// Per layer, over the steps: the 2-norm of (card minus oracle) over the 2-norm of the change the oracle made
class LayerTally {
public:
    // Layers 1 and up: the input of layer 0 (the embedding) is not in the traces
    void add(const std::vector<std::vector<float>>& card, const std::vector<std::vector<float>>& oracle) {
        const size_t n = std::min(card.size(), oracle.size());
        dev_.resize(n);
        if (n) width_ = oracle[0].size();
        for (size_t l = 1; l < n; l++) {
            const std::vector<float>& in = card[l - 1];
            double num = 0, den = 0;
            for (size_t i = 0; i < oracle[l].size(); i++) {
                const double dn = card[l][i] - oracle[l][i], ch = oracle[l][i] - in[i];
                num += dn * dn, den += ch * ch;
            }
            dev_[l].push_back(den > 0 ? std::sqrt(num / den) : 0.0);
        }
    }
    double median(size_t l) const {
        std::vector<double> v = dev_[l];
        std::nth_element(v.begin(), v.begin() + (long)v.size() / 2, v.end());
        return v[v.size() / 2];
    }
    double worst(size_t l) const { return *std::max_element(dev_[l].begin(), dev_[l].end()); }
    size_t layers() const { return dev_.size(); }
    size_t width() const { return width_; }
    size_t steps() const { return dev_.size() < 2 ? 0 : dev_[1].size(); }

private:
    std::vector<std::vector<double>> dev_;
    size_t width_ = 0;
};

// The oracle rounds its activations to int8 as the card does (and its KV rows if TONA_LAYERS_KV8 is set)
inline void layers_setup(bool fault) {
    if (std::getenv("TONA_LAYERS_KV8")) tona::ref::set_q8_kv(true);
    tona::ref::set_q8_act(true);
    tona::ref::set_fault(fault);
}

// The residual after each layer: a backend that taps more than once per layer (Ornith: after the mixer and after the
// layer) writes slots / n_layer slots per layer, the last of them at the end of the layer
inline std::vector<std::vector<float>> layer_ends(std::vector<std::vector<float>> slots, size_t n_layer) {
    const size_t per_layer = n_layer ? slots.size() / n_layer : 0;
    if (per_layer < 2) return slots;
    std::vector<std::vector<float>> ends;
    ends.reserve(n_layer);
    for (size_t l = 0; l < n_layer; l++) ends.push_back(std::move(slots[l * per_layer + per_layer - 1]));
    return ends;
}

// One step: the oracle takes the card's residual of the pass it just ran as the input of every layer
inline void layer_step(tona::ref::Oracle& ref, int32_t token, TapReader& tap, LayerTally& tally, size_t n_layer) {
    std::vector<std::vector<float>> card = layer_ends(tap.next(), n_layer);
    if (card.empty()) throw std::runtime_error("--layers: the card wrote no tap for this step");
    tona::ref::Trace trace;
    trace.forced_residual.assign(card.begin(), card.end() - 1);
    ref.step(token, &trace);
    tally.add(card, trace.residual);
}

// The median over the steps per layer; true unless a layer is far above the others (a fault shows up there)
inline bool layer_report(const LayerTally& t, bool fault) {
    double worst_median = 0, worst_any = 0;
    for (size_t l = 1; l < t.layers(); l++) {
        std::printf("Layer %zu: median %.3e, worst %.3e over %zu steps\n", l, t.median(l), t.worst(l), t.steps());
        worst_median = std::max(worst_median, t.median(l)), worst_any = std::max(worst_any, t.worst(l));
    }
    std::printf("Layers: width %zu, worst median %.3e, worst of any step %.3e%s\n", t.width(), worst_median, worst_any,
                fault ? " (the oracle carries the fault)" : "");
    return true;
}

// Every step the oracle takes the card's residual as the input of each layer; no top-1 or logits comparison
struct LayersRun {
    size_t n_gen, vocab, n_layer;
    bool fault;
    bool prefill;  // the prompt goes through the card's prefill (run_layers_prefill)
};
inline bool run_layers_prefill(tona::backend::Backend& be, tona::ref::Oracle& ref, const std::vector<int32_t>& ids,
                               const LayersRun& run);

inline bool run_layers(tona::backend::Backend& be, tona::ref::Oracle& ref, const std::vector<int32_t>& ids,
                       const LayersRun& run) {
    if (run.prefill) return run_layers_prefill(be, ref, ids, run);
    const auto [n_gen, vocab, n_layer, fault, prefill] = run;
    (void)prefill;
    TapReader tap(std::getenv("TONA_TAP_OUT"));
    layers_setup(fault);
    LayerTally tally;
    int32_t next = -1;
    for (size_t i = 0; i < ids.size() + n_gen; i++) {
        const int32_t token = i < ids.size() ? ids[i] : next;
        const float* lg = be.forward(&token, 1);
        layer_step(ref, token, tap, tally, n_layer);
        next = (int32_t)(std::max_element(lg, lg + vocab) - lg);
        be.commit(1);
    }
    return layer_report(tally, fault);
}

// --layers prefill: the prompt goes through the card's prefill first, which writes one tap record per token (the layer
// ends of the chunks, core/prefill_tap.h); then the oracle steps the prompt and takes each record as the inputs of its
// layers. A fault on the card (TONA_TAP_FAULT_ATTN_SCALE) shows at the layers it touches, not only in the logits.
inline bool run_layers_prefill(tona::backend::Backend& be, tona::ref::Oracle& ref, const std::vector<int32_t>& ids,
                               const LayersRun& run) {
    TapReader tap(std::getenv("TONA_TAP_OUT"));
    layers_setup(false);
    be.prefill(ids.data(), (int)ids.size());
    LayerTally tally;
    for (const int32_t token : ids) layer_step(ref, token, tap, tally, run.n_layer);
    return layer_report(tally, false);
}

}  // namespace tona::check
