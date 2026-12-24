// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Header-only dynamic KV layer-by-layer reallocation and shrink-before-alloc templates (host-testable without CUDA
// SDK).
#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "base/env.h"
#include "core/memory/kv_dynamic.h"
#include "core/memory/priority.h"

namespace tona::cuda {

// First step of a KV that grows in steps (TONA_KV_STEP_INIT; core/memory/kv_dynamic.h)
inline int64_t kv_step_init_env() { return env::integer("TONA_KV_STEP_INIT", backend::kDefaultKvStepInit); }

// What the plan reads from the environment, read once when the limits are made: the rule of the cache asks for a plan
// at thousands of points of one start, and every read of the environment is a scan of all variables
struct PlanEnv {
    int64_t kv_step_init = kv_step_init_env();                        // TONA_KV_STEP_INIT
    double test_stash_reserve_gb = backend::test_stash_reserve_gb();  // TONA_TEST_STASH_RESERVE_GB
};

// The V tensor has the size of the K tensor unless v_* says otherwise: the int8 cache keeps K and V in one row of the K
// tensor and gives V no bytes
inline constexpr size_t kKvSameAsK = static_cast<size_t>(-1);

struct KvGrowSpec {
    size_t n_layers = 0;
    int64_t new_cap = 0;
    size_t new_bytes = 0;
    size_t copy_bytes = 0;
    size_t v_new_bytes = kKvSameAsK;
    size_t v_copy_bytes = kKvSameAsK;
};

struct KvShrinkSpec {
    int64_t init_cap = 0;
    size_t init_bytes = 0;
    size_t v_init_bytes = kKvSameAsK;
};

namespace detail {

template <typename Buf, typename AllocFn, typename CopySyncFn>
void replace_kv_buf(Buf& dst, size_t new_bytes, size_t copy_bytes, AllocFn& alloc_fn, CopySyncFn& copy_sync_fn,
                    bool is_k) {
    if (dst.bytes() >= new_bytes) return;
    Buf next = alloc_fn(new_bytes);
    if (copy_bytes > 0 && dst.raw() != nullptr) copy_sync_fn(next, dst, copy_bytes, is_k);
    dst = std::move(next);
}

}  // namespace detail

// Reallocates kv_k and kv_v one tensor at a time (allocate, copy, sync, move-assign) so peak transient VRAM overhead
// stays bounded by a single half-layer tensor instead of 2x all layers simultaneously. On partial failure, kv_cap stays
// at its previous value and every layer retains at least kv_cap cells with intact [0..copy_bytes) contents.
template <typename Buf, typename AllocFn, typename CopySyncFn>
void grow_kv_layers(std::vector<Buf>& kv_k, std::vector<Buf>& kv_v, int64_t& kv_cap, const KvGrowSpec& spec,
                    AllocFn&& alloc_fn, CopySyncFn&& copy_sync_fn) {
    for (size_t i = 0; i < spec.n_layers; ++i) {
        detail::replace_kv_buf(kv_k[i], spec.new_bytes, spec.copy_bytes, alloc_fn, copy_sync_fn, true);
        detail::replace_kv_buf(kv_v[i], spec.v_new_bytes == kKvSameAsK ? spec.new_bytes : spec.v_new_bytes,
                               spec.v_copy_bytes == kKvSameAsK ? spec.copy_bytes : spec.v_copy_bytes, alloc_fn,
                               copy_sync_fn, false);
    }
    kv_cap = spec.new_cap;
}

// Frees all existing KV buffers before allocating init_cap buffers so shrinking never transiently spikes VRAM.
// Also normalizes slots left with oversized or empty layers after an earlier partial-OOM grow/shrink.
template <typename Buf, typename AllocFn>
bool shrink_kv_layers(std::vector<Buf>& kv_k, std::vector<Buf>& kv_v, int64_t& kv_cap, const KvShrinkSpec& spec,
                      AllocFn&& alloc_fn) {
    const size_t n = kv_k.size();
    if (n == 0 || kv_v.size() != n) return false;
    const size_t v_init = spec.v_init_bytes == kKvSameAsK ? spec.init_bytes : spec.v_init_bytes;
    bool need = (kv_cap != spec.init_cap);
    for (size_t i = 0; !need && i < n; ++i) {
        if (kv_k[i].bytes() != spec.init_bytes || kv_v[i].bytes() != v_init) need = true;
    }
    if (!need) return false;
    for (size_t i = 0; i < n; ++i) {
        kv_k[i].reset();
        kv_v[i].reset();
    }
    kv_cap = 0;
    for (size_t i = 0; i < n; ++i) {
        kv_k[i] = alloc_fn(spec.init_bytes);
        kv_v[i] = alloc_fn(v_init);
    }
    kv_cap = spec.init_cap;
    return true;
}

// Grows the K and V buffers of one head that holds a whole [positions, row] F16 plane each (the MTP heads), one plane
// at a time (allocate, copy, free the old plane), so the transient is one old plane and not a whole pair. A failed
// allocation leaves each plane either as it was or already grown; the caller keeps its cell count at the old value,
// which both planes hold, and the next call grows only what is still small. Any pointer may have changed then.
// What a head's growth needs beyond its final planes: the old plane that lives beside the new one (`plane_row` bytes a
// cell), the same step walk as the engine's growth (kv_growth_peak_cells)
inline size_t kv_head_growth_peak_bytes(int64_t max_ctx, size_t plane_row, int64_t step_init) {
    return static_cast<size_t>(backend::kv_growth_peak_cells(max_ctx, step_init)) * plane_row;
}

// The bytes of one head's planes: V has its own when the row is int8 (K and V in the K plane, V empty)
struct KvPairSpec {
    size_t new_bytes = 0;
    size_t live_bytes = 0;
    size_t v_new_bytes = kKvSameAsK;
    size_t v_live_bytes = kKvSameAsK;
};

template <typename Buf, typename AllocFn, typename CopyFn>
void grow_kv_pair(Buf& k, Buf& v, const KvPairSpec& spec, AllocFn&& alloc_fn, CopyFn&& copy_fn) {
    const auto grow = [&](Buf& plane, size_t bytes, size_t live) {
        if (plane.bytes() >= bytes) return;
        Buf next = alloc_fn(bytes);
        if (live > 0 && plane.raw() != nullptr) copy_fn(next, plane, live);
        plane = std::move(next);
    };
    grow(k, spec.new_bytes, spec.live_bytes);
    grow(v, spec.v_new_bytes == kKvSameAsK ? spec.new_bytes : spec.v_new_bytes,
         spec.v_live_bytes == kKvSameAsK ? spec.live_bytes : spec.v_live_bytes);
}

}  // namespace tona::cuda
