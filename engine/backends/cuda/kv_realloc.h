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

namespace tona::cuda {

// First step of a KV that grows in steps (TONA_KV_STEP_INIT; core/memory/kv_dynamic.h)
inline int64_t kv_step_init_env() { return env::integer("TONA_KV_STEP_INIT", backend::kDefaultKvStepInit); }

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

// Grows the K and V buffers of one head that holds a whole [positions, row] F16 plane each (the MTP heads): the new
// pair is allocated first, so a failed allocation leaves the old pair as it was
template <typename Buf, typename AllocFn, typename CopyFn>
void grow_kv_pair(Buf& k, Buf& v, size_t new_bytes, size_t live_bytes, AllocFn&& alloc_fn, CopyFn&& copy_fn) {
    if (k.bytes() >= new_bytes && v.bytes() >= new_bytes) return;
    Buf nk = alloc_fn(new_bytes);
    Buf nv = alloc_fn(new_bytes);
    if (live_bytes > 0 && k.raw() != nullptr) copy_fn(nk, k, live_bytes);
    if (live_bytes > 0 && v.raw() != nullptr) copy_fn(nv, v, live_bytes);
    k = std::move(nk);
    v = std::move(nv);
}

}  // namespace tona::cuda
