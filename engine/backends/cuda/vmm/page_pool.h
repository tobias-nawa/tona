// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The pool of device memory pages of the CUDA backends (#1638): the driver calls behind core/memory/page_pool.h. Each
// page is one allocation handle (cuMemCreate) of the card's granule, made once; an address range is reserved once
// (cuMemAddressReserve) and gets pages mapped at its tail or loses them (cuMemMap, cuMemUnmap), so the range's base
// pointer never changes and captured graphs stay valid (test V2: replay after unmap, after a new handle, after the same
// handle moved to another range). The driver functions come through the runtime's entry points, so nothing links
// libcuda. Nothing here runs while a pass runs; the caller moves pages between two passes.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/memory/page_pool.h"

namespace tona::cuda {

class CudaPagePool {
public:
    CudaPagePool() = default;
    CudaPagePool(const CudaPagePool&) = delete;
    CudaPagePool& operator=(const CudaPagePool&) = delete;
    ~CudaPagePool();

    // True where this card and driver map pages (virtual memory management attribute) and the entry points exist
    static bool supported(int device);
    // The granule of this card: pages, offsets and sizes are multiples of it (0: not supported)
    static size_t granule_of(int device);

    // Query the granule, create `pages` handles. False (nothing held) when the card has no room or no support.
    bool init(int device, int pages);
    size_t granule() const { return granule_; }
    int pages() const { return books_ ? books_->total() : 0; }
    // True after a rollback failed; subsequent mutations are refused so books and mappings cannot diverge further
    bool faulted() const { return faulted_; }

    // Reserve an address range of `max_pages` pages; returns its id (>= 0), or -1. The base never changes.
    int add_range(int max_pages);
    uint8_t* base(int range) const { return reinterpret_cast<uint8_t*>(bases_[static_cast<size_t>(range)]); }
    tona::backend::PagePool& books() { return *books_; }
    const tona::backend::PagePool& books_const() const { return *books_; }

    // Run the calls in order; `done` is how many were made. False at the first call that failed, with `done` set.
    bool apply(const std::vector<tona::backend::PageOp>& ops, size_t& done);
    // Run a batch of the books: commit when every call was made, else undo the calls made and restore the books
    bool run(const std::vector<tona::backend::PageOp>& ops);
    // Unmap mapped pages, free reserved address ranges, release allocation handles, and clear faulted state
    void reset();

private:
    bool map_one(const tona::backend::PageOp& op);
    bool unmap_one(const tona::backend::PageOp& op);
    void release_all();

    int device_ = 0;
    size_t granule_ = 0;
    std::vector<unsigned long long> handles_;  // CUmemGenericAllocationHandle
    std::vector<unsigned long long> bases_;    // CUdeviceptr of each range
    std::vector<int> max_pages_;
    tona::backend::PagePool* books_ = nullptr;
    bool faulted_ = false;
};

}  // namespace tona::cuda
