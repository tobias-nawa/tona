// Router lookahead of an offloaded MoE layer: the router of layer l + 1 applied to the input of layer l predicts the
// experts of the next layer (65 % of the top 10 with 10 candidates, 92 % with 32 on the Coder,
// research/measurements/2026-10-24-expert-prediction.md). The GPU leaves kK candidates per token; the host reads them
// with the route of the layer. observe() scores the prediction of the previous layer against the experts that the
// layer routes (TONA_LA_STATS=1 prints the recall) and keeps the candidates of the next one.
#pragma once
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "backend/cuda/device.h"
#include "backend/cuda/feat_dump.h"
#include "backend/cuda/plan.h"

namespace tona::cuda {

// Experts copied ahead per layer by default: the best of the sweeps on the RTX 4090 VM, passive wait policy, server
// decode, one SHA (research/measurements/2026-11-30-cuda-expert-cache-4090.md): Ornith MTP 2 of the top 8 candidates
// (+9 %), Bolt dflash 4 (+11.5 %), Coder MTP 3 (+3.9 %); more copies cost more than they save (Ornith 8 of 16: -23 %,
// Bolt 10 of 16: -7 %).
constexpr int kPrefetchOrnith = 2;
constexpr int kPrefetchBolt = 4;
constexpr int kPrefetchCoderLearned = 4;  // with the learned gate (gate_sidecar.h), set by Q4Runner
constexpr int kPrefetchCoder =
    3;  // Coder MTP: 3 copies +3.9 %, 2: +3.0 %, 4: +2.9 %, 1: +0.8 % (lower precision of the top 8)

class Lookahead {
public:
    static constexpr int kK = 24;

    void init(size_t max_tokens) {
        d_ids_.alloc(max_tokens * kK * sizeof(int));
        d_w_.alloc(max_tokens * kK * sizeof(float));
        h_ids_.alloc(max_tokens * kK * sizeof(int));
        stats_ = std::getenv("TONA_LA_STATS") != nullptr;
    }
    FeatDump& dump() { return dump_; }
    int* d_ids() { return d_ids_.as<int>(); }
    float* d_w() { return d_w_.as<float>(); }

    // Enqueued before the route event: the candidates of the next layer, valid when `has_next`
    void d2h(int nb, bool has_next, cudaStream_t st) {
        pending_ = has_next;
        if (!has_next) return;
        cuda_check(cudaMemcpyAsync(h_ids_.as<int>(), d_ids_.as<int>(), static_cast<size_t>(nb) * kK * sizeof(int),
                                   cudaMemcpyDeviceToHost, st),
                   "d2h lookahead");
        if (dump_.on()) dump_.d2h(nb, st);
    }

    // The candidates for `layer` (kK per token, best first) when the last observe() produced them for this token count
    const int* candidates(uint32_t layer, int nb) const {
        return (pred_layer_ == layer && pred_nb_ == nb) ? pred_.data() : nullptr;
    }

    // After the route sync of layer l: score the prediction made for it, keep the candidates for l + 1
    void observe(uint32_t l, int nb, int nu, const int* ids, const LruCache& cache) {
        if (stats_ && pred_layer_ == l && pred_nb_ == nb) score(nb, nu, ids, cache);
        if (pending_ && dump_.on()) dump_.write(l, nb);
        if (pending_) {
            pred_.assign(h_ids_.as<int>(), h_ids_.as<int>() + static_cast<size_t>(nb) * kK);
            pred_layer_ = l + 1;
            pred_nb_ = nb;
            pending_ = false;
        } else {
            pred_layer_ = ~0u;
        }
    }

private:
    static constexpr int kCuts[3] = {8, 16, 24};

    void score(int nb, int nu, const int* ids, const LruCache& cache) {
        std::vector<uint8_t> actual(cache_n(cache), 0);
        int n_act = 0, n_miss = 0;
        for (int i = 0; i < nb * nu; ++i) {
            if (!actual[ids[i]]) {
                actual[ids[i]] = 1;
                ++n_act;
                n_miss += cache.lookup(ids[i]) < 0;
            }
        }
        for (int c = 0; c < 3; ++c) {
            std::vector<uint8_t> in_pred(actual.size(), 0);
            for (int b = 0; b < nb; ++b)
                for (int k = 0; k < kCuts[c]; ++k) in_pred[pred_[static_cast<size_t>(b) * kK + k]] = 1;
            for (size_t e = 0; e < actual.size(); ++e) {
                if (!in_pred[e]) continue;
                ++cand_[c];
                const bool miss = cache.lookup(static_cast<int>(e)) < 0;
                if (miss) ++cand_miss_[c];
                if (actual[e]) {
                    ++hit_act_[c];
                    if (miss) ++hit_miss_[c];
                }
            }
        }
        act_ += n_act;
        miss_ += n_miss;
        if (++plans_ % 4000 == 0) print();
    }
    static size_t cache_n(const LruCache&) { return 512; }

    void print() const {
        std::fprintf(stderr, "LASTATS plans %lld: per layer-pass %.1f experts, %.2f misses;",
                     static_cast<long long>(plans_), static_cast<double>(act_) / plans_,
                     static_cast<double>(miss_) / plans_);
        for (int c = 0; c < 3; ++c)
            std::fprintf(stderr,
                         " top%d: recall %.1f %%, of misses %.1f %%, %.1f candidates not resident of which %.1f used;",
                         kCuts[c], 100.0 * hit_act_[c] / act_, 100.0 * hit_miss_[c] / std::max<int64_t>(1, miss_),
                         static_cast<double>(cand_miss_[c]) / plans_, static_cast<double>(hit_miss_[c]) / plans_);
        std::fputc('\n', stderr);
    }

    FeatDump dump_;
    DevBuf d_ids_, d_w_;
    PinnedBuf h_ids_;
    std::vector<int> pred_;
    uint32_t pred_layer_ = ~0u;
    int pred_nb_ = 0;
    bool pending_ = false;
    bool stats_ = false;
    int64_t plans_ = 0, act_ = 0, miss_ = 0;
    int64_t cand_[3] = {}, cand_miss_[3] = {}, hit_act_[3] = {}, hit_miss_[3] = {};
};

}  // namespace tona::cuda
