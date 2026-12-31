// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure C++ transactional LRU cache, pin-refill commit, and abort-table helpers for the Metal expert arena (no Metal
// SDK required), shared by arena.mm, arena_cold.mm, arena_purge.mm, arena_govern.mm, and host unit tests.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/experts/stamp_lru.h"

namespace tona::metal {

struct StagedExpert {
    uint32_t layer = 0;
    int expert = -1;
    int slot = -1;    // >= 0 for LRU cache slot, -1 for transient staging slot
    uint64_t at = 0;  // arena byte offset
};

// Transactional per-layer LRU cache metadata for cold experts:
// - stage_slot() evicts any previous occupant (whose memory is about to be overwritten) and reserves the slot
//   without publishing the incoming expert in cof/cexp.
// - commit() publishes staged experts only after all pread jobs complete.
// - rollback() leaves staged slots empty (cexp = -1, ctick = 0) and cof[expert] = -1 so a failed I/O never
//   exposes partial or unread bytes as a cache hit.
struct ArenaLru {
    uint32_t layers = 0;
    uint32_t experts = 0;
    int lru = 0;
    std::vector<uint64_t> coff;   // [layer][slot]: arena byte offset
    std::vector<int> cexp;        // [layer][slot]: expert in slot, -1: free, -2: block freed
    std::vector<uint64_t> ctick;  // [layer][slot]: stop tick of last use or in-flight reservation
    std::vector<int16_t> cof;     // [layer][expert]: cache slot, -1: not cached

    void reset(uint32_t n_layers, uint32_t n_experts, int slots_per_layer) {
        layers = n_layers;
        experts = n_experts;
        lru = slots_per_layer;
        coff.assign((size_t)layers * (size_t)lru, 0);
        clear_entries();
    }

    void clear_entries() {
        cexp.assign((size_t)layers * (size_t)lru, -1);
        ctick.assign((size_t)layers * (size_t)lru, 0);
        cof.assign((size_t)layers * (size_t)experts, -1);
    }

    int16_t lookup(uint32_t l, int e) const {
        if (lru <= 0 || l >= layers || e < 0 || (uint32_t)e >= experts) return -1;
        return cof[(size_t)l * experts + (size_t)e];
    }

    // Touch an already-cached expert and return its arena offset. Caller verifies lookup(l, e) >= 0.
    uint64_t touch(uint32_t l, int e, uint64_t tick) {
        const size_t c0 = (size_t)l * (size_t)lru;
        const int16_t slot = cof[(size_t)l * experts + (size_t)e];
        ctick[c0 + (size_t)slot] = tick;
        return coff[c0 + (size_t)slot];
    }

    // Reserve a free or least-recently-used slot for layer l without installing the new expert yet.
    // Returns slot index >= 0 (writing displaced expert to *evicted_expert or -1, and slot offset to *out_at),
    // or -1 if no slot is available for this tick.
    int stage_slot(uint32_t l, uint64_t tick, int* evicted_expert, uint64_t* out_at) {
        if (evicted_expert) *evicted_expert = -1;
        if (lru <= 0 || l >= layers) return -1;
        const size_t c0 = (size_t)l * (size_t)lru;
        const int v = backend::least_recent_slot(
            lru, [&](int k) { return ctick[c0 + (size_t)k]; },
            [&](int k) { return cexp[c0 + (size_t)k] != -2 && ctick[c0 + (size_t)k] < tick; });
        if (v < 0) return -1;
        const size_t vidx = c0 + (size_t)v;
        if (cexp[vidx] >= 0) {
            const int old_e = cexp[vidx];
            cof[(size_t)l * experts + (size_t)old_e] = -1;
            if (evicted_expert) *evicted_expert = old_e;
        }
        cexp[vidx] = -1;
        ctick[vidx] = tick;
        if (out_at) *out_at = coff[vidx];
        return v;
    }

    void commit(const std::vector<StagedExpert>& staged, uint64_t tick) noexcept {
        for (const StagedExpert& s : staged) {
            if (s.slot < 0 || s.layer >= layers || s.expert < 0 || (uint32_t)s.expert >= experts) continue;
            const size_t idx = (size_t)s.layer * (size_t)lru + (size_t)s.slot;
            if (cexp[idx] == -2) continue;
            cexp[idx] = s.expert;
            ctick[idx] = tick;
            cof[(size_t)s.layer * experts + (size_t)s.expert] = (int16_t)s.slot;
        }
    }

    void rollback(const std::vector<StagedExpert>& staged) noexcept {
        for (const StagedExpert& s : staged) {
            if (s.slot < 0 || s.layer >= layers) continue;
            const size_t idx = (size_t)s.layer * (size_t)lru + (size_t)s.slot;
            if (cexp[idx] == -2) continue;
            cexp[idx] = -1;
            ctick[idx] = 0;
        }
    }

    void evict_expert(uint32_t l, int e) noexcept {
        if (lru <= 0 || l >= layers || e < 0 || (uint32_t)e >= experts) return;
        int16_t& c = cof[(size_t)l * experts + (size_t)e];
        if (c >= 0) {
            cexp[(size_t)l * (size_t)lru + (size_t)c] = -1;
            ctick[(size_t)l * (size_t)lru + (size_t)c] = 0;
            c = -1;
        }
    }
};

// Atomically zero every 64-bit GPU address in tab[layers][3][experts] and publish with a release fence so released
// GPU command-buffer encoders observe nullptr instead of reading unloaded, volatile, or purged arena blocks.
inline void arena_zero_table(uint64_t* tab, uint32_t layers, uint32_t experts) noexcept {
    if (!tab) return;
    const size_t n = (size_t)layers * 3u * (size_t)experts;
    for (size_t i = 0; i < n; ++i) {
#if defined(_MSC_VER)
        static_cast<volatile uint64_t*>(tab)[i] = 0;
#else
        __atomic_store_n(&tab[i], uint64_t{0}, __ATOMIC_RELAXED);
#endif
    }
    std::atomic_thread_fence(std::memory_order_release);
}

// Mark refilled pins valid only after pread completes.
inline void arena_commit_pins(std::vector<uint8_t>& pin_ok, const std::vector<int32_t>& refilled) noexcept {
    for (int32_t p : refilled) {
        if (p >= 0 && (size_t)p < pin_ok.size()) pin_ok[(size_t)p] = 1;
    }
}

}  // namespace tona::metal
