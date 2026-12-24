// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The lendable block of the CUDA backends: one device allocation that holds the expert slots of the last layers. The
// first layers of it (borrow_units, counted from the end of the model) are the ones the prefill borrows as its
// workspace; behind them come extra layers that only a loan (Backend::lend_scratch) uses, so a bigger request than the
// prefill needs lends more layers without making any prefill evict more. Every layer keeps its slot count: nothing at
// rest changes, a loan only costs the misses that refill the evicted layers. Pure arithmetic, tested on the host.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <vector>

#include "base/env.h"

namespace tona::cuda {

struct LendBlock {
    int n_units = 0;  // layers of the model (or MoE blocks for Bolt)
    int first = 0;    // first unit of the prefill part
    int extra = 0;    // units before `first` that only a loan uses
    size_t prefill_bytes = 0;
    size_t total_bytes = 0;
    std::vector<size_t> offset;  // of unit u - (first - extra), bytes into the block; extras follow the prefill part

    int units() const { return n_units - first + extra; }
    // Offset of unit `u` (first - extra <= u < n_units) in the block
    size_t offset_of(int u) const { return offset[static_cast<size_t>(u - (first - extra))]; }

    // Units of the block's prefix that hold `bytes` (the loan evicts exactly these); 0 when the block is too small
    int units_for(size_t bytes) const {
        size_t sum = 0;
        for (int k = 0; k < units(); ++k) {
            sum += unit_bytes_at(k);
            if (sum >= bytes) return k + 1;
        }
        return 0;
    }
    // The prefix of k units (the block starts at its first unit) is units [evict_start(k), +k): the first k units of
    // the prefill part, or all of it and the nearest extras, which end at the last unit of the model
    int evict_start(int k) const {
        const int own = n_units - first;
        return k <= own ? first : first - (k - own);
    }

    std::vector<size_t> bytes_in_block_order;
    size_t unit_bytes_at(int k) const { return bytes_in_block_order[static_cast<size_t>(k)]; }
};

// `unit_bytes[u]`: bytes of the slots of unit u (each matrix rounded to 256 bytes by the caller). `borrow_units`: the
// units of the prefill part. `want`: bytes a loan may ask for; extras are added until the block holds them, never
// beyond `max_units` in all (the layers of the model: nothing but their cached experts is lost, so no other limit
// holds).
inline LendBlock plan_lend_block(const std::vector<size_t>& unit_bytes, int borrow_units, size_t want, int max_units) {
    LendBlock b;
    b.n_units = static_cast<int>(unit_bytes.size());
    b.first = b.n_units - borrow_units;
    size_t total = 0;
    for (int u = b.first; u < b.n_units; ++u) {
        b.bytes_in_block_order.push_back(unit_bytes[static_cast<size_t>(u)]);
        total += unit_bytes[static_cast<size_t>(u)];
    }
    b.prefill_bytes = total;
    while (total < want && borrow_units + b.extra < max_units && b.first - b.extra > 0) {
        ++b.extra;
        const size_t add = unit_bytes[static_cast<size_t>(b.first - b.extra)];
        b.bytes_in_block_order.push_back(add);
        total += add;
    }
    b.total_bytes = total;
    size_t at = 0;
    b.offset.assign(static_cast<size_t>(b.units()), 0);
    for (int u = b.first; u < b.n_units; ++u) {
        b.offset[static_cast<size_t>(u - (b.first - b.extra))] = at;
        at += unit_bytes[static_cast<size_t>(u)];
    }
    for (int e = 1; e <= b.extra; ++e) {
        const int u = b.first - e;
        b.offset[static_cast<size_t>(u - (b.first - b.extra))] = at;
        at += unit_bytes[static_cast<size_t>(u)];
    }
    return b;
}

// One line under TONA_VRAM_LOG when a loan took `units` layers for `bytes` (the same words as the HIP backend)
inline void log_lend(size_t bytes, int units) {
    if (env::text("TONA_VRAM_LOG"))
        std::fprintf(stderr, "Image encoder: %.0f MB lent from the slots of the last %d layers\n", bytes / 1e6, units);
}

}  // namespace tona::cuda
