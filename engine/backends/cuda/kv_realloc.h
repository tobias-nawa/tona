// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Header-only dynamic KV layer-by-layer reallocation and shrink-before-alloc templates (host-testable without CUDA
// SDK).
#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace tona::cuda {

struct KvGrowSpec {
    size_t n_layers = 0;
    int64_t new_cap = 0;
    size_t new_bytes = 0;
    size_t copy_bytes = 0;
};

struct KvShrinkSpec {
    int64_t init_cap = 0;
    size_t init_bytes = 0;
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
        detail::replace_kv_buf(kv_v[i], spec.new_bytes, spec.copy_bytes, alloc_fn, copy_sync_fn, false);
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
    bool need = (kv_cap != spec.init_cap);
    for (size_t i = 0; !need && i < n; ++i) {
        if (kv_k[i].bytes() != spec.init_bytes || kv_v[i].bytes() != spec.init_bytes) need = true;
    }
    if (!need) return false;
    for (size_t i = 0; i < n; ++i) {
        kv_k[i].reset();
        kv_v[i].reset();
    }
    kv_cap = 0;
    for (size_t i = 0; i < n; ++i) {
        kv_k[i] = alloc_fn(spec.init_bytes);
        kv_v[i] = alloc_fn(spec.init_bytes);
    }
    kv_cap = spec.init_cap;
    return true;
}

}  // namespace tona::cuda
