// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The residual of every prompt token after every layer of a prefill (TONA_TAP_OUT, test only), for tona-check --layers
// prefill. A backend copies the rows of a chunk after a layer to the host and calls add(); after the prefill, write()
// puts one record per token into the file of the per-step tap: int32 {slots, d, 1, position}, then one row of d floats
// per slot, slot l being the end of layer l. Each record has the layout of a decode step, so the reader and the
// oracle's forced residual (one token at a time) are the ones of the decode check. Prefill runs layer by layer over a
// group of chunks, so rows of one token arrive over time; the position, not the order, joins them.
// Memory: tokens x layers x d floats. It is a check of a mini model, not a product feature.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <vector>

#include "base/env.h"

namespace tona::backend {

class PrefillTapRows {
public:
    PrefillTapRows(int n_layer, int d) : n_layer_(n_layer), d_(d) {}

    // rows: n rows of d floats, the residual of the tokens at pos0 ... pos0 + n - 1 after `layer`
    void add(int layer, int64_t pos0, int n, const float* rows) {
        for (int i = 0; i < n; i++) {
            Token& t = tokens_[pos0 + i];
            if (t.slots.empty()) t.slots.assign((size_t)n_layer_ * (size_t)d_, 0.0f);
            std::memcpy(t.slots.data() + (size_t)layer * (size_t)d_, rows + (size_t)i * (size_t)d_,
                        (size_t)d_ * sizeof(float));
            if (layer + 1 > t.have) t.have = layer + 1;
        }
    }

    // One record per token in position order; the slots are the layers the token went through
    void write(std::FILE* fp) {
        if (!fp) return;
        for (const auto& [pos, t] : tokens_) {
            const int32_t hd[4] = {t.have, d_, 1, (int32_t)pos};
            std::fwrite(hd, sizeof hd, 1, fp);
            std::fwrite(t.slots.data(), sizeof(float), (size_t)t.have * (size_t)d_, fp);
        }
        std::fflush(fp);
        tokens_.clear();
    }

    size_t tokens() const { return tokens_.size(); }

private:
    struct Token {
        std::vector<float> slots;
        int have = 0;
    };
    int n_layer_, d_;
    std::map<int64_t, Token> tokens_;
};

// The test fault of the prefill attention: TONA_TAP_FAULT_ATTN_SCALE multiplies the scale of every model's prefill
// attention (the proof that the layer check sees a wrong scale). Honored only with the tap file, so that the variable
// cannot change a serving run.
inline float tap_attn_fault_scale() {
    static const float f = env::text("TONA_TAP_OUT") ? (float)env::number("TONA_TAP_FAULT_ATTN_SCALE", 1.0) : 1.0f;
    return f;
}

// The rows and the file of a backend whose prefill taps the layers: open() at construction (the reader of tona-check
// opens the file after the backend exists), add() per layer and chunk, done() after the prefill. Off without the file.
class PrefillTapSink {
public:
    PrefillTapSink() = default;
    PrefillTapSink(const PrefillTapSink&) = delete;
    PrefillTapSink& operator=(const PrefillTapSink&) = delete;
    ~PrefillTapSink() {
        if (fp_) std::fclose(fp_);
    }

    void open(int n_layer, int width, const char* path = env::text("TONA_TAP_OUT")) {
        if (!path || fp_) return;
        fp_ = std::fopen(path, "wb");
        if (fp_) rows_ = std::make_unique<PrefillTapRows>(n_layer, width);
    }
    bool on() const { return fp_ != nullptr; }
    void add(int layer, int64_t pos0, int n, const float* rows) {
        if (on()) rows_->add(layer, pos0, n, rows);
    }
    void done() {
        if (on()) rows_->write(fp_);
    }

private:
    std::FILE* fp_ = nullptr;
    std::unique_ptr<PrefillTapRows> rows_;
};

}  // namespace tona::backend
