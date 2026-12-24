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
#include <vector>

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

}  // namespace tona::backend
