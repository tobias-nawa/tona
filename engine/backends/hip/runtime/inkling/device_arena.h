// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#pragma once

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/hip/kernels/matvec/matvec.h"
#include "backends/hip/platform/vram_sysfs.h"
#include "backends/hip/start_terms.h"

namespace tona::gpu::inkling {

namespace arena_detail {
inline void check(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string("DeviceArena ") + what + ": " + hipGetErrorString(e));
}
}  // namespace arena_detail

// Device buffers that live as long as the model, taken from a few large blocks. The driver rounds every hipMalloc up
// to its 2 MiB granule, so ~1,000 separate buffers cost ~0.7 GiB of a 16 GiB card beyond their size (measured: 723 MiB
// for 1,077 allocations of 13.7 GiB). Here a small buffer is a slice of a block, a large one (at least half a block)
// is its own allocation, whose rounding is below 2 MiB. Every slice is followed by kMatvecReadPad bytes that belong
// to the block, and the block is zeroed once, so a kernel that reads past the end of its buffer reads defined bytes.
class DeviceArena {
public:
    static constexpr size_t kSliceAlign = 256;  // hipMalloc's own minimum alignment

    DeviceArena() = default;
    DeviceArena(const DeviceArena&) = delete;
    DeviceArena& operator=(const DeviceArena&) = delete;
    ~DeviceArena() { release(); }

    // block_bytes: the size of one block; a tail of at most one block stays unused per arena, so callers pass a
    // fraction of the card (see block_bytes_for)
    void* alloc(size_t bytes, size_t block_bytes) {
        const size_t need = round_up(bytes + kMatvecReadPad, kSliceAlign);
        if (need <= left_) {  // a block that was reserved for what follows takes buffers of any size
            void* p = cur_;
            cur_ += need, left_ -= need;
            return p;
        }
        if (need * 2 >= block_bytes) return take_block(bytes + kMatvecReadPad, false);
        if (need > left_) {
            cur_ = static_cast<char*>(take_block(block_bytes, true));
            left_ = block_bytes;
        }
        void* p = cur_;
        cur_ += need, left_ -= need;
        return p;
    }

    // Takes one block of `bytes` (zeroed) that the next buffers are cut from, whatever their size, until it is used up:
    // for a caller that knows its total up front, the rounding of the driver is paid once
    void reserve(size_t bytes) {
        if (bytes == 0) return;
        cur_ = static_cast<char*>(take_block(round_up(bytes, kSliceAlign), true));
        left_ = round_up(bytes, kSliceAlign);
    }

    void release() noexcept {
        for (void* p : blocks_) (void)hipFree(p);
        blocks_.clear(), sizes_.clear(), cur_ = nullptr, left_ = 0;
    }

    // What the card holds for this arena: every hipMalloc rounded up to the driver's granule (measured on gfx1200: the
    // card's figure equals this sum within 1 MiB for buffers, caches and the drafter). `allocations` counts them.
    size_t card_bytes(size_t granule) const {
        size_t sum = 0;
        for (size_t b : sizes_) sum += round_up(b, granule);
        return sum;
    }
    size_t allocations() const { return sizes_.size(); }
    // The unused rest of the current block: allocated, held by the card, and in no buffer
    size_t tail_bytes() const { return left_; }

    // One block is a 512th of the card: the unused tail is then below 0.2 % of it, and a buffer of 1/1024 of the
    // card or more is its own allocation
    static size_t block_bytes_for(size_t card_bytes) {
        return std::max<size_t>(
            static_cast<size_t>(tona::backend::hip_arena_block_bytes(static_cast<int64_t>(card_bytes))),
            4 * kSliceAlign);
    }

private:
    static size_t round_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

    void* take_block(size_t bytes, bool zero) {
        void* p = nullptr;
        arena_detail::check(hipMalloc(&p, bytes), "hipMalloc");
        blocks_.push_back(p);
        sizes_.push_back(bytes);
        if (zero) arena_detail::check(hipMemset(p, 0, bytes), "hipMemset");
        return p;
    }

    std::vector<void*> blocks_;
    std::vector<size_t> sizes_;  // the bytes of each hipMalloc, for card_bytes
    char* cur_ = nullptr;
    size_t left_ = 0;
};

// The driver's allocation granule (the smallest the device rounds a hipMalloc up to), read once; 2 MiB when the query
// fails (the value measured on gfx1200)
inline size_t arena_granule_bytes() {
    static const size_t granule = [] {
        constexpr size_t kMeasured = size_t{2} << 20;
        hipMemAllocationProp prop{};
        prop.type = hipMemAllocationTypePinned;
        prop.location.type = hipMemLocationTypeDevice;
        int dev = 0;
        size_t g = 0;
        if (hipGetDevice(&dev) != hipSuccess) return kMeasured;
        prop.location.id = dev;
        if (hipMemGetAllocationGranularity(&g, &prop, hipMemAllocationGranularityMinimum) != hipSuccess || g == 0)
            return kMeasured;
        return g;
    }();
    return granule;
}

// Block size for this card (total device memory, read once)
inline size_t arena_block_bytes() {
    static const size_t block = [] {
        return DeviceArena::block_bytes_for(static_cast<size_t>(vram_info_sysfs().total));
    }();
    return block;
}

}  // namespace tona::gpu::inkling
