// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The experts that sit in the VRAM slots of a layer before the first pass: the most picked ones of the user's profile
// (TONA_EXPERT_PROFILE, core/experts/expert_profile.h) instead of the first n by index. Pure host code shared by the
// CUDA weight upload and the slot caches, which must agree on which expert holds which slot.
#pragma once

#include <algorithm>
#include <cstdint>
#include <exception>
#include <string>
#include <vector>

#include "base/env.h"
#include "core/experts/expert_layout.h"
#include "core/experts/expert_profile.h"

namespace tona::backend {

// Per layer: expert indices, most picked first, from the user's profile. Empty when there is none, "none" is set, the
// file is missing, or it does not belong to this model (one line to `log`): the experts keep their index order.
template <class Log>
std::vector<std::vector<int>> profile_hot_first(const ExpertLayout& layout, const std::string& file, Log&& log) {
    const char* path = !file.empty() ? file.c_str() : env::text("TONA_EXPERT_PROFILE");
    if (!path || std::string(path) == "none") return {};
    std::vector<uint32_t> counts;
    try {
        counts = read_expert_profile(path, layout, "experts");
    } catch (const std::exception& e) {
        log(std::string(e.what()) + "; the experts keep their index order");
        return {};
    }
    if (counts.empty()) return {};
    std::vector<std::vector<int>> out(layout.layers());
    for (uint32_t l = 0; l < layout.layers(); l++)
        out[l] = experts_by_count(counts.data() + layout.offset(l), (int)layout.experts(l));
    return out;
}

// Per layer: how often the routers picked the layer's experts in the user's profile (the counts summed); empty when
// there is no usable profile. The pinned tier pins the most used layers first and gives the least used back first.
template <class Log>
std::vector<int64_t> profile_layer_use(const ExpertLayout& layout, const std::string& file, Log&& log) {
    const char* path = !file.empty() ? file.c_str() : env::text("TONA_EXPERT_PROFILE");
    if (!path || std::string(path) == "none") return {};
    std::vector<uint32_t> counts;
    try {
        counts = read_expert_profile(path, layout, "experts");
    } catch (const std::exception& e) {
        log(std::string(e.what()));
        return {};
    }
    if (counts.empty()) return {};
    std::vector<int64_t> use(layout.layers(), 0);
    for (uint32_t l = 0; l < layout.layers(); l++)
        for (uint32_t e = 0; e < layout.experts(l); e++) use[l] += counts[layout.offset(l) + e];
    return use;
}

// The expert of each slot: the first `n_slots` of `hot_first`, sorted by index so that neighbors in the file are
// neighbors in VRAM and copy as one run. Empty `hot_first`: slot i holds expert i (the index order).
inline std::vector<int> seeded_slot_experts(const std::vector<int>& hot_first, int n_slots) {
    std::vector<int> slot_expert;
    if (hot_first.empty()) {
        slot_expert.resize((size_t)std::max(0, n_slots));
        for (size_t i = 0; i < slot_expert.size(); i++) slot_expert[i] = (int)i;
        return slot_expert;
    }
    const size_t n = std::min<size_t>((size_t)std::max(0, n_slots), hot_first.size());
    slot_expert.assign(hot_first.begin(), hot_first.begin() + (std::ptrdiff_t)n);
    std::sort(slot_expert.begin(), slot_expert.end());
    return slot_expert;
}

// Runs of consecutive experts in slot order: copy(first_slot, first_expert, count) once per run
template <class Copy>
void for_each_expert_run(const std::vector<int>& slot_expert, Copy&& copy) {
    size_t i = 0;
    while (i < slot_expert.size()) {
        size_t j = i + 1;
        while (j < slot_expert.size() && slot_expert[j] == slot_expert[j - 1] + 1) j++;
        copy((int)i, slot_expert[i], (int)(j - i));
        i = j;
    }
}

}  // namespace tona::backend
