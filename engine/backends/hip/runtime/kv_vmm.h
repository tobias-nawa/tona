// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Chunked HIP VMM arena for VRAM-resident KV caches and QSA indexer pools (vAttention, arXiv:2405.04437).
// Each buffer reserves a contiguous VA slice up to max_ctx (0 physical VRAM) from one monotonic arena and physically
// backs 2 MiB chunks on demand as pos grows, keeping its VA base fixed (zero pointer re-patching during growth).
// On release, chunks are unmapped and permanently retired in backend::VaLedger so a freed VA range is never remapped
// (avoiding ROCm/TheRock #8744 stale GPU TLB writes).
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/memory/kv_dynamic.h"

namespace tona::gpu {

class KvVmmArena {
public:
    static constexpr size_t kReadPad = 128;

    KvVmmArena() = default;
    KvVmmArena(const KvVmmArena&) = delete;
    KvVmmArena& operator=(const KvVmmArena&) = delete;
    ~KvVmmArena() { release(); }

    // Probe HIP VMM support and reserve the monotonic VA arena. Returns false when TONA_KV_VMM=0 or the runtime does
    // not support VMM; the caller falls back to ordinary hipMalloc.
    bool open(size_t va_bytes = 0);
    // Unmap all live regions and free the VA arena (device must be idle).
    void release() noexcept;

    bool on() const { return arena_base_ != nullptr; }
    size_t granule() const { return state_.granule(); }
    size_t committed_total() const { return state_.committed_total(); }
    size_t va_remaining() const { return state_.va_remaining(); }
    size_t round_up(size_t bytes) const { return state_.round_up(bytes); }

    // Reserve a fresh monotonic VA slice for up to max_bytes (+ kReadPad). Returns region id >= 0, or -1 if VMM is
    // off or VA space is exhausted (caller falls back to hipMalloc).
    int alloc_region(size_t max_bytes);

    // Ensure at least needed_bytes (+ kReadPad when needed_bytes > 0) are physically mapped in region id. Returns the
    // delta bytes newly committed (0 on the O(1) already-committed fast path). Throws on physical VRAM allocation
    // error.
    size_t ensure_committed(int id, size_t needed_bytes);

    // Unmap and release all physical chunks of region id; its VA stays dead in VaLedger. Returns freed physical bytes.
    size_t release_region(int id) noexcept;

    uint8_t* base(int id) const;
    size_t committed(int id) const;
    size_t reserved(int id) const;
    size_t pending_commit_bytes(int id, size_t needed_bytes) const;

private:
    struct Entry {
        backend::VmmRegion region;
        std::vector<hipMemGenericAllocationHandle_t> handles;
    };

    hipError_t map_chunks(Entry& e, const std::vector<backend::VmmChunkSpec>& to_map);
    void unmap_handles(const std::vector<backend::VmmChunkSpec>& chunks,
                       const std::vector<hipMemGenericAllocationHandle_t>& handles, size_t count) noexcept;

    uint8_t* arena_base_ = nullptr;
    size_t arena_bytes_ = 0;
    hipMemAllocationProp prop_ = {};
    hipMemAccessDesc access_ = {};
    backend::VmmArenaState state_;
    std::vector<Entry> entries_;
};

}  // namespace tona::gpu
