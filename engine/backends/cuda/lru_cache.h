// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Per-layer expert slot cache of the offload engine (host-testable, no CUDA).
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

namespace tona::cuda {

// Per-layer fixed-capacity LRU slot cache mapping expert IDs [0..n_expert) to VRAM slots [0..n_slots).
class LruCache {
public:
    LruCache() = default;
    LruCache(int n_expert, int n_slots) { reset(n_expert, n_slots); }

    void reset(int n_expert, int n_slots) {
        n_expert_ = n_expert;
        n_slots_ = std::clamp(n_slots, 0, n_expert);
        exp_to_slot_.assign(n_expert_, -1);
        slot_to_exp_.assign(n_slots_, -1);
        slot_stamp_.assign(n_slots_, 0);
        stamp_ = 0;
        empty_count_ = 0;
        for (int s = 0; s < n_slots_; ++s) {
            exp_to_slot_[s] = s;
            slot_to_exp_[s] = s;
            slot_stamp_[s] = ++stamp_;
        }
    }

    // Before the first pass: slot s holds slot_expert[s] (core/experts/slot_seed.h). The experts nearer the front of
    // hot_first (most picked first; empty: index order) get the newer stamps, so the least picked leave first.
    void seed(const std::vector<int>& slot_expert, const std::vector<int>& hot_first) {
        if (static_cast<int>(slot_expert.size()) != n_slots_) return;
        std::vector<int> rank(n_expert_);
        for (int e = 0; e < n_expert_; ++e) rank[e] = e + 1;  // index order, as reset(): the higher index is the newer
        for (size_t r = 0; r < hot_first.size() && r < static_cast<size_t>(n_expert_); ++r)
            if (hot_first[r] >= 0 && hot_first[r] < n_expert_)
                rank[hot_first[r]] = n_expert_ - static_cast<int>(r);  // 1 for the least picked
        std::fill(exp_to_slot_.begin(), exp_to_slot_.end(), -1);
        stamp_ = 0;
        for (int s = 0; s < n_slots_; ++s) {
            const int e = slot_expert[s];
            slot_to_exp_[s] = e;
            exp_to_slot_[e] = s;
            slot_stamp_[s] = static_cast<uint64_t>(rank[e]);
            stamp_ = std::max(stamp_, slot_stamp_[s]);
        }
    }

    void invalidate_all() {
        std::fill(exp_to_slot_.begin(), exp_to_slot_.end(), -1);
        std::fill(slot_to_exp_.begin(), slot_to_exp_.end(), -1);
        std::fill(slot_stamp_.begin(), slot_stamp_.end(), 0);
        stamp_ = 0;
        empty_count_ = n_slots_;
    }

    int lookup(int exp_id) const { return (exp_id >= 0 && exp_id < n_expert_) ? exp_to_slot_[exp_id] : -1; }

    void touch_slot(int slot) {
        if (slot >= 0 && slot < n_slots_) slot_stamp_[slot] = ++stamp_;
    }

    // Pick least-recently-used slot whose current expert is not pinned in pinned_exp[0..n_expert)
    // and not already reserved in taken_slots[0..n_slots).
    int pick_victim(const std::vector<uint8_t>& pinned_exp, const std::vector<uint8_t>* taken_slots = nullptr) const {
        int best = -1;
        uint64_t best_stamp = UINT64_MAX;
        for (int s = 0; s < n_slots_; ++s) {
            if (taken_slots && s < static_cast<int>(taken_slots->size()) && (*taken_slots)[s]) continue;
            const int e = slot_to_exp_[s];
            if (e >= 0 && e < static_cast<int>(pinned_exp.size()) && pinned_exp[e]) continue;
            if (slot_stamp_[s] < best_stamp) {
                best_stamp = slot_stamp_[s];
                best = s;
            }
        }
        return best;
    }

    void install(int slot, int exp_id) {
        if (slot < 0 || slot >= n_slots_ || exp_id < 0 || exp_id >= n_expert_) return;
        const int old = slot_to_exp_[slot];
        if (old < 0 && empty_count_ > 0) --empty_count_;
        if (old >= 0 && old < n_expert_) exp_to_slot_[old] = -1;
        slot_to_exp_[slot] = exp_id;
        exp_to_slot_[exp_id] = slot;
        slot_stamp_[slot] = ++stamp_;
    }

    int n_expert() const { return n_expert_; }
    int n_slots() const { return n_slots_; }
    bool has_empty() const { return empty_count_ > 0; }
    int slot_expert(int slot) const { return slot_to_exp_[slot]; }

private:
    int n_expert_ = 0;
    int n_slots_ = 0;
    int empty_count_ = 0;
    std::vector<int> exp_to_slot_;
    std::vector<int> slot_to_exp_;
    std::vector<uint64_t> slot_stamp_;
    uint64_t stamp_ = 0;
};

}  // namespace tona::cuda
