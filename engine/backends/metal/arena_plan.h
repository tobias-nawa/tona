// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure C++ Metal expert-arena planning and staging bounds math (no Metal SDK required), shared by arena.mm,
// arena_cold.mm, and host unit tests on Linux and macOS.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "core/experts/expert_layout.h"
#include "core/experts/expert_tiers.h"

namespace tona::metal {

struct ArenaPlanInput {
    uint32_t layers = 0;
    uint32_t experts = 0;
    std::vector<uint64_t> span;     // [layers]: bytes of one expert's three slots
    std::vector<uint32_t> profile;  // [layers * experts]: usage counts
    int64_t budget = 0;             // arena byte budget
    int lru = 0;                    // requested cache slots per layer
    bool all_cold = false;          // true when governor or churn may evict any layer's pins
};

struct ArenaPlan {
    std::vector<std::pair<uint32_t, int>> pins;  // (layer, expert), most used first
    uint64_t pinned_bytes = 0;
    uint64_t cache_bytes = 0;
    uint64_t staging_bytes = 0;
    int lru = 0;

    uint64_t total_bytes() const { return pinned_bytes + cache_bytes + staging_bytes; }
};

// Every expert fits: no cache, it would hold RAM that no cold expert uses. Experts the governor frees later are the
// least used and come through the staging slots.
inline int arena_lru_fitting(const std::vector<uint64_t>& span, uint32_t experts, int lru, int64_t budget) {
    uint64_t all_pins = 0, stage_all = 0;
    for (uint64_t s : span) {
        all_pins += (uint64_t)experts * s;
        stage_all = std::max<uint64_t>(stage_all, (uint64_t)experts * s);
    }
    return budget >= 0 && (uint64_t)budget >= all_pins + stage_all ? 0 : lru;
}

// Minimum staging bytes needed to hold all cold experts of the worst-case layer.
inline uint64_t arena_staging_bytes(const std::vector<uint64_t>& span, uint32_t experts,
                                    const std::vector<size_t>& pinned_per_layer, bool all_cold) {
    uint64_t staging = 0;
    for (size_t l = 0; l < span.size(); l++) {
        const size_t cold = all_cold ? (size_t)experts : (size_t)experts - pinned_per_layer[l];
        staging = std::max<uint64_t>(staging, (uint64_t)cold * span[l]);
    }
    return staging;
}

// Fixed-point pin selection over the shared profile ranking before final monotonic trimming.
inline std::vector<std::vector<int>> select_arena_pins(const ArenaPlanInput& in, const backend::ExpertLayout& layout,
                                                       uint64_t cache_bytes) {
    const std::vector<size_t> bytes(in.span.begin(), in.span.end());
    const uint64_t budget_u = in.budget > 0 ? (uint64_t)in.budget : 0;
    int64_t pin_budget = in.budget > (int64_t)cache_bytes ? in.budget - (int64_t)cache_bytes : 0;
    std::vector<std::vector<int>> chosen(in.layers);
    std::vector<size_t> pinned_cnt(in.layers, 0);
    for (int it = 0; it < 8; it++) {
        chosen = backend::select_pinned(layout, in.profile, bytes, 0, pin_budget);
        uint64_t pinned = 0;
        for (uint32_t l = 0; l < in.layers; l++) {
            pinned_cnt[l] = chosen[l].size();
            pinned += (uint64_t)pinned_cnt[l] * in.span[l];
        }
        const uint64_t staging = arena_staging_bytes(in.span, in.experts, pinned_cnt, in.all_cold);
        if (pinned + staging + cache_bytes <= budget_u) break;
        const uint64_t over = pinned + staging + cache_bytes - budget_u;
        pin_budget = over >= (uint64_t)pin_budget ? 0 : pin_budget - (int64_t)over;
    }
    return chosen;
}

// Plans pinned experts, cache, and staging bytes so that staging_bytes always covers max_l(cold[l] * span[l]) and
// total_bytes() <= budget whenever n == 0 fits; if even n == 0 exceeds budget, returns n == 0 with staging_bytes
// covering max_l(experts * span[l]) (matching the all_cold fallback).
inline ArenaPlan plan_arena(const ArenaPlanInput& in) {
    ArenaPlan out;
    if (in.layers == 0 || in.experts == 0 || in.span.size() != in.layers) return out;
    out.lru = arena_lru_fitting(in.span, in.experts, std::max(0, in.lru), in.budget);
    for (uint32_t l = 0; l < in.layers; l++) out.cache_bytes += (uint64_t)out.lru * in.span[l];
    const auto layout = backend::ExpertLayout::uniform(in.layers, in.experts);
    const std::vector<std::vector<int>> chosen = select_arena_pins(in, layout, out.cache_bytes);
    std::vector<size_t> pinned_cnt(in.layers, 0);
    for (uint32_t l = 0; l < in.layers; l++) {
        pinned_cnt[l] = chosen[l].size();
        out.pinned_bytes += (uint64_t)chosen[l].size() * in.span[l];
        for (int e : chosen[l]) out.pins.emplace_back(l, e);
    }
    // Most used first, ties as select_pinned: freeing the last blocks frees the least used experts
    std::stable_sort(out.pins.begin(), out.pins.end(), [&](const auto& a, const auto& b) {
        return in.profile[layout.offset(a.first) + (size_t)a.second] >
               in.profile[layout.offset(b.first) + (size_t)b.second];
    });
    const uint64_t budget_u = in.budget > 0 ? (uint64_t)in.budget : 0;
    out.staging_bytes = arena_staging_bytes(in.span, in.experts, pinned_cnt, in.all_cold);
    // Removing a pin drops pinned_bytes by span[l] and raises staging_bytes by at most span[l], so total_bytes() is
    // monotonically non-increasing down to n == 0 (where staging_bytes == max_l(experts * span[l])).
    while (!out.pins.empty() && out.total_bytes() > budget_u) {
        const uint32_t l = out.pins.back().first;
        out.pins.pop_back();
        pinned_cnt[l]--;
        out.pinned_bytes -= in.span[l];
        if (!in.all_cold) {
            const uint64_t cold_bytes = (uint64_t)(in.experts - pinned_cnt[l]) * in.span[l];
            out.staging_bytes = std::max(out.staging_bytes, cold_bytes);
        }
    }
    out.staging_bytes = arena_staging_bytes(in.span, in.experts, pinned_cnt, in.all_cold);
    return out;
}

// Reserves one staging slot of `span` bytes inside [staging_base, staging_base + staging_bytes).
// Throws before advancing `staging` if the slot would exceed the staging buffer.
inline uint64_t arena_alloc_staging(uint64_t& staging, uint64_t staging_base, uint64_t staging_bytes, uint64_t span) {
    if (staging < staging_base) throw std::runtime_error("Metal arena: staging buffer overflow");
    const uint64_t used = staging - staging_base;
    if (used > staging_bytes || span > staging_bytes - used)
        throw std::runtime_error("Metal arena: staging buffer overflow");
    const uint64_t slot = staging;
    staging += span;
    return slot;
}

struct PieceWindow {
    uint64_t file_at = 0;  // page-aligned start in the shard
    uint64_t bytes = 0;    // read length, page-rounded except when clamped to shard EOF
    uint64_t skew = 0;     // expert start offset inside [file_at, file_at + bytes)
};

// Plans the page-aligned pread window for one expert matrix inside a shard of `file_size` bytes.
// Clamps the rounded-up end to `file_size` so non-page-aligned shards do not read past EOF.
inline PieceWindow plan_piece_window(uint64_t at, uint64_t expert_bytes, uint64_t page, uint64_t file_size) {
    if (page == 0) throw std::runtime_error("Metal arena: invalid page size");
    if (at > file_size || expert_bytes > file_size - at)
        throw std::runtime_error("Metal arena: expert slice exceeds shard size");
    const uint64_t file_at = (at / page) * page;
    const uint64_t raw_end = at + expert_bytes;
    const uint64_t rem = raw_end % page;
    uint64_t rounded_end = raw_end;
    if (rem != 0) {
        const uint64_t pad = page - rem;
        rounded_end = pad > std::numeric_limits<uint64_t>::max() - raw_end ? file_size : raw_end + pad;
    }
    const uint64_t end = std::min(rounded_end, file_size);
    return {file_at, end - file_at, at - file_at};
}

// Exclusive page-aligned end of the inner whole-page range to invalidate with msync(MS_INVALIDATE).
// Excludes the final (possibly partial or shared) page without unsigned underflow.
inline uint64_t plan_drop_cache_end(uint64_t file_at, uint64_t bytes, uint64_t page) {
    if (page == 0 || bytes == 0 || bytes > std::numeric_limits<uint64_t>::max() - file_at) return 0;
    const uint64_t end_excl = file_at + bytes;
    return end_excl > page ? ((end_excl - 1) / page) * page : 0;
}

}  // namespace tona::metal
