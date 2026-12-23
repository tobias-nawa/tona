// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Which routed experts of each layer stay in VRAM when the card cannot hold all of them: the most picked ones first.
// The pick counts come from the user's own profile file (TONA_EXPERT_PROFILE, core/experts/expert_profile.h) or from
// the profile that ships with the model (expert_profile_data.h); without either every expert counts the same and the
// order is the index order. The same table gives the planner the share of picks that the coldest n experts of a layer
// take, so the loss of a missing expert follows from what the router really picks.
#pragma once

#include <algorithm>
#include <cstdint>
#include <exception>
#include <string>
#include <vector>

#include "base/env.h"
#include "core/experts/expert_profile.h"

namespace tona::backend {

struct PickOrder {
    std::vector<std::vector<int>> hot_first;  // per layer: expert indices, most picked first
    // cold_share[n]: mean over the layers of the share of picks on the n least picked experts (0 at n = 0, 1 at n =
    // experts). Without a profile it is n / experts: every expert counts the same.
    std::vector<double> cold_share;
    bool profiled = false;

    // Share of picks that go to the n least picked experts; n between the entries is interpolated
    double share_of_coldest(double n) const {
        if (cold_share.size() < 2) return 0.0;
        const double top = (double)(cold_share.size() - 1);
        const double x = std::clamp(n, 0.0, top);
        const size_t lo = (size_t)x;
        const size_t hi = std::min(lo + 1, cold_share.size() - 1);
        return cold_share[lo] + (cold_share[hi] - cold_share[lo]) * (x - (double)lo);
    }
};

// counts: layers * experts values (one profile per layer), or null for the index order
inline PickOrder make_pick_order(int layers, int experts, const uint32_t* counts) {
    PickOrder o;
    o.hot_first.resize((size_t)layers);
    o.cold_share.assign((size_t)experts + 1, 0.0);
    for (int l = 0; l < layers; l++) {
        const uint32_t* c = counts ? counts + (size_t)l * (size_t)experts : nullptr;
        o.hot_first[(size_t)l] = experts_by_count(c, experts);
        double total = 0;
        for (int e = 0; c && e < experts; e++) total += c[e];
        double cum = 0;
        for (int n = 1; n <= experts; n++) {
            const int e = o.hot_first[(size_t)l][(size_t)(experts - n)];  // the n-th coldest
            cum += (c && total > 0) ? c[e] / total : 1.0 / experts;
            o.cold_share[(size_t)n] += cum / layers;
        }
    }
    o.profiled = counts != nullptr;
    return o;
}

// What a shipped profile belongs to: one model file. A profile of another layout or quantization is never used.
struct ExpertProfileKey {
    uint32_t layers = 0, experts = 0, type = 0, in = 0, rows = 0;  // type: quantization of the expert tensors
    bool operator==(const ExpertProfileKey&) const = default;
};

struct ShippedExpertProfile {
    ExpertProfileKey key;
    std::vector<uint32_t> counts;  // layers * experts, empty: none shipped
    // cold_share (see PickOrder) measured on text that was not in the corpus the counts came from, experts + 1 values;
    // the planner takes the larger of this and the share of the counts themselves, so the loss is never promised too
    // low
    std::vector<double> held_out_cold_share;
};

// The profile of the user (TONA_EXPERT_PROFILE; "none": the index order), else the shipped one when it belongs to this
// model, else none. `log` receives one line when a profile is not used.
template <class Log>
PickOrder default_pick_order(const ExpertProfileKey& key, const ShippedExpertProfile& shipped, Log&& log) {
    const int L = (int)key.layers, E = (int)key.experts;
    const char* path = env::text("TONA_EXPERT_PROFILE");
    if (path && std::string(path) == "none") return make_pick_order(L, E, nullptr);  // index order, no shipped profile
    if (path) {
        try {
            const std::vector<uint32_t> own =
                read_expert_profile(path, ExpertLayout::uniform(key.layers, key.experts), "experts");
            if (!own.empty()) return make_pick_order(L, E, own.data());
        } catch (const std::exception& e) {
            log(std::string(e.what()) + "; the experts keep their index order");
            return make_pick_order(L, E, nullptr);
        }
    }
    if (shipped.counts.empty()) return make_pick_order(L, E, nullptr);
    if (shipped.key == key && shipped.counts.size() == (size_t)L * (size_t)E) {
        PickOrder o = make_pick_order(L, E, shipped.counts.data());
        if (shipped.held_out_cold_share.size() == o.cold_share.size())
            for (size_t n = 0; n < o.cold_share.size(); n++)
                o.cold_share[n] = std::max(o.cold_share[n], shipped.held_out_cold_share[n]);
        return o;
    }
    log("the shipped expert profile is for another model file; the experts keep their index order");
    return make_pick_order(L, E, nullptr);
}

}  // namespace tona::backend
