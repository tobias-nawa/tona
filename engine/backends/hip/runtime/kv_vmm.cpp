// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// HIP VMM wrapper for chunked VRAM KV and indexer pools (gpu/kv_vmm.h).
#include "backends/hip/runtime/kv_vmm.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <format>
#include <stdexcept>

#include "base/env.h"

namespace tona::gpu {

namespace {

size_t round_up_gran(size_t v, size_t g) { return g > 0 ? (v + g - 1) / g * g : v; }

// Reserve a monotonic VA arena, stepping down if the requested size exceeds the platform's VA limit.
void* reserve_arena_va(size_t want, size_t gran, size_t& got) {
    const std::array<size_t, 3> tries = {want, (size_t)16 << 30, (size_t)4 << 30};
    for (size_t sz : tries) {
        const size_t aligned = round_up_gran(sz, gran);
        if (aligned == 0) continue;
        void* va = nullptr;
        if (hipMemAddressReserve(&va, aligned, gran, nullptr, 0) == hipSuccess && va) {
            got = aligned;
            return va;
        }
    }
    return nullptr;
}

}  // namespace

bool KvVmmArena::open(size_t va_bytes) {
    if (on()) return true;
#ifdef _WIN32
    if (env::integer("TONA_KV_VMM", 0) == 0) return false;
#else
    if (env::integer("TONA_KV_VMM", 1) == 0) return false;
#endif
    prop_ = {};
    prop_.type = hipMemAllocationTypePinned;
    prop_.location.type = hipMemLocationTypeDevice;
    prop_.location.id = 0;
    access_.location = prop_.location;
    access_.flags = hipMemAccessFlagsProtReadWrite;
    size_t gran = 0;
    const hipError_t ge = hipMemGetAllocationGranularity(&gran, &prop_, hipMemAllocationGranularityRecommended);
    if (ge != hipSuccess || gran == 0) {
        if (env::text("TONA_VRAM_LOG"))
            std::fprintf(stderr, "KV VMM: granularity probe failed (%s), using hipMalloc\n", hipGetErrorString(ge));
        return false;
    }
    const size_t want =
        va_bytes > 0 ? va_bytes : (size_t)std::max<int64_t>(4, env::integer("TONA_KV_VMM_VA_GB", 64)) << 30;
    size_t got = 0;
    void* va = reserve_arena_va(want, gran, got);
    if (!va) {
        if (env::text("TONA_VRAM_LOG")) std::fprintf(stderr, "KV VMM: address reservation failed, using hipMalloc\n");
        return false;
    }
    arena_base_ = static_cast<uint8_t*>(va);
    arena_bytes_ = got;
    state_.init(reinterpret_cast<uint64_t>(arena_base_), arena_bytes_, gran);
    if (env::text("TONA_VRAM_LOG"))
        std::fprintf(stderr, "KV VMM: reserved %.0f GB VA arena (%.0f MiB chunk granule)\n", (double)arena_bytes_ / 1e9,
                     (double)gran / 1048576.0);
    return true;
}

void KvVmmArena::release() noexcept {
    if (!arena_base_) return;
    (void)hipDeviceSynchronize();
    for (int id = 0; id < (int)entries_.size(); id++) (void)release_region(id);
    entries_.clear();
    (void)hipMemAddressFree(arena_base_, arena_bytes_);
    arena_base_ = nullptr;
    arena_bytes_ = 0;
}

int KvVmmArena::alloc_region(size_t max_bytes) {
    if (!on() || max_bytes == 0) return -1;
    backend::VmmRegion r = state_.reserve_region(max_bytes + kReadPad);
    if (!r.valid()) return -1;
    for (size_t i = 0; i < entries_.size(); i++) {
        if (!entries_[i].region.valid()) {
            entries_[i].region = std::move(r);
            entries_[i].handles.clear();
            return (int)i;
        }
    }
    entries_.push_back({std::move(r), {}});
    return (int)entries_.size() - 1;
}

void KvVmmArena::unmap_handles(const std::vector<backend::VmmChunkSpec>& chunks,
                               const std::vector<hipMemGenericAllocationHandle_t>& handles, size_t count) noexcept {
    for (size_t i = 0; i < count; i++) {
        (void)hipMemUnmap(reinterpret_cast<void*>(chunks[i].va), chunks[i].bytes);
        (void)hipMemRelease(handles[i]);
    }
}

hipError_t KvVmmArena::map_chunks(Entry& e, const std::vector<backend::VmmChunkSpec>& to_map) {
    std::vector<hipMemGenericAllocationHandle_t> fresh;
    fresh.reserve(to_map.size());
    size_t mapped = 0;
    hipError_t err = hipSuccess;
    for (const backend::VmmChunkSpec& c : to_map) {
        hipMemGenericAllocationHandle_t h = {};
        err = hipMemCreate(&h, c.bytes, &prop_, 0);
        if (err != hipSuccess) break;
        fresh.push_back(h);
        err = hipMemMap(reinterpret_cast<void*>(c.va), c.bytes, 0, h, 0);
        if (err != hipSuccess) {
            (void)hipMemRelease(h);
            fresh.pop_back();
            break;
        }
        mapped++;
    }
    if (err == hipSuccess && !to_map.empty()) {
        const size_t total = (to_map.back().va + to_map.back().bytes) - to_map.front().va;
        err = hipMemSetAccess(reinterpret_cast<void*>(to_map.front().va), total, &access_, 1);
    }
    if (err != hipSuccess) {
        unmap_handles(to_map, fresh, mapped);
        return err;
    }
    e.handles.insert(e.handles.end(), fresh.begin(), fresh.end());
    return hipSuccess;
}

size_t KvVmmArena::ensure_committed(int id, size_t needed_bytes) {
    if (id < 0 || (size_t)id >= entries_.size() || needed_bytes == 0) return 0;
    Entry& e = entries_[id];
    const size_t target = std::min(e.region.reserved, state_.round_up(needed_bytes + kReadPad));
    if (target <= e.region.committed) return 0;
    std::vector<backend::VmmChunkSpec> to_map;
    if (!state_.plan_commit(e.region, target, to_map))
        throw std::runtime_error("gpu::Mega: KV VMM commit refused by VA ledger");
    const hipError_t err = map_chunks(e, to_map);
    if (err != hipSuccess) {
        state_.abort_tail(e.region, to_map.size());
        throw std::runtime_error(std::format("gpu::Mega: KV VMM commit of {} bytes failed ({})",
                                             to_map.size() * state_.granule(), hipGetErrorString(err)));
    }
    return to_map.size() * state_.granule();
}

size_t KvVmmArena::release_region(int id) noexcept {
    if (id < 0 || (size_t)id >= entries_.size() || !entries_[id].region.valid()) return 0;
    Entry& e = entries_[id];
    std::vector<backend::VmmChunkSpec> freed;
    const size_t bytes = state_.release_region(e.region, freed);
    const size_t n = std::min(freed.size(), e.handles.size());
    unmap_handles(freed, e.handles, n);
    e.handles.clear();
    return bytes;
}

uint8_t* KvVmmArena::base(int id) const {
    return (id >= 0 && (size_t)id < entries_.size() && entries_[id].region.valid())
               ? reinterpret_cast<uint8_t*>(entries_[id].region.base)
               : nullptr;
}

size_t KvVmmArena::committed(int id) const {
    return (id >= 0 && (size_t)id < entries_.size()) ? entries_[id].region.committed : 0;
}

size_t KvVmmArena::reserved(int id) const {
    return (id >= 0 && (size_t)id < entries_.size()) ? entries_[id].region.reserved : 0;
}

size_t KvVmmArena::pending_commit_bytes(int id, size_t needed_bytes) const {
    if (id < 0 || (size_t)id >= entries_.size() || needed_bytes == 0) return 0;
    const Entry& e = entries_[id];
    if (!e.region.valid()) return 0;
    const size_t target = std::min(e.region.reserved, state_.round_up(needed_bytes + kReadPad));
    return target > e.region.committed ? target - e.region.committed : 0;
}

}  // namespace tona::gpu
