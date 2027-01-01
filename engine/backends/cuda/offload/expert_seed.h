// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Which experts start in the VRAM slots of each layer when the card cannot hold all of them: the most picked ones of
// the user's profile (TONA_EXPERT_PROFILE) instead of the first n by index. The weight upload and the slot cache both
// ask this object, so they agree on which expert holds which slot. Without a profile nothing changes: slot i holds
// expert i.
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include "backends/cuda/offload/lru_cache.h"
#include "core/experts/slot_seed.h"

namespace tona::cuda {

class ExpertSeed {
public:
    ExpertSeed() = default;
    // `wanted`: false when every expert is resident (nothing to choose). `layout`: the experts of every layer of the
    // profile file, in the layer order the profile was written for
    // `file`: the profile of --profile; empty: TONA_EXPERT_PROFILE
    ExpertSeed(bool wanted, const backend::ExpertLayout& layout, const std::string& file, const char* who) {
        if (!wanted) return;
        const auto log = [who](const std::string& msg) { std::fprintf(stderr, "%s: %s\n", who, msg.c_str()); };
        hot_first_ = backend::profile_hot_first(layout, file, log);
        if (!hot_first_.empty()) layer_use_ = backend::profile_layer_use(layout, file, [](const std::string&) {});
    }

    bool active() const { return !hot_first_.empty(); }

    // Picks of the layer's experts in the profile (the pinned tier's ranking); 0 without a profile
    int64_t layer_use(size_t layer) const { return layer < layer_use_.size() ? layer_use_[layer] : 0; }

    // Experts of `layer` in the slots 0..n_slots-1; empty without a profile (the first n_slots by index)
    std::vector<int> slot_experts(size_t layer, int n_slots) const {
        if (layer >= hot_first_.size()) return {};
        return backend::seeded_slot_experts(hot_first_[layer], n_slots);
    }

    // The cache of `layer` as it is after the upload of slot_experts()
    void seed_cache(LruCache& cache, size_t layer) const {
        if (layer >= hot_first_.size()) return;
        cache.seed(slot_experts(layer, cache.n_slots()), hot_first_[layer]);
    }

private:
    std::vector<std::vector<int>> hot_first_;  // per layer, most picked first; empty: no profile
    std::vector<int64_t> layer_use_;           // per layer, the counts summed; empty: no profile
};

// Copies the experts of `slot_experts` (slot i holds expert slot_experts[i]) of a stacked expert tensor to `dst` in
// runs of neighbors: h2d(dst_bytes, src_bytes, count). An empty list copies the first `n_slots` experts as one run.
template <class H2d>
void upload_expert_slots(const uint8_t* src, uint8_t* dst, size_t exp_bytes, int n_slots,
                         const std::vector<int>& slot_experts, H2d&& h2d) {
    if (slot_experts.empty()) {
        h2d(dst, src, static_cast<size_t>(n_slots) * exp_bytes);
        return;
    }
    backend::for_each_expert_run(slot_experts, [&](int slot, int expert, int n) {
        h2d(dst + static_cast<size_t>(slot) * exp_bytes, src + static_cast<size_t>(expert) * exp_bytes,
            static_cast<size_t>(n) * exp_bytes);
    });
}

}  // namespace tona::cuda
