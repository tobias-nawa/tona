// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The expert slots of the layers on pages of the pool (#1638): one reserved address range per layer with the slots as
// records (core/memory/slot_record.h), pages mapped at its tail. A layer holds floor(pages * granule / stride) slots,
// and the layers share the pages unevenly where that gives a slot more (core/memory/page_split.h). The base pointer of
// a layer never changes, so kernels and captured graphs keep their addresses; slots are added or taken only at the
// tail, between two passes. The caller resizes the layer's LruCache by the same count (lru_cache.h grow, shrink).
#pragma once

#include <cstddef>
#include <vector>

#include "backends/cuda/vmm/page_pool.h"
#include "core/memory/slot_record.h"

namespace tona::cuda {

struct SlotPoolShape {
    tona::backend::SlotRecord record;
    int layers = 0;
    int max_slots = 0;  // the most any layer can hold: its range is reserved for it
    int pages = 0;      // pages for all layers together
    int min_slots = 1;  // fewest slots of any layer: a pass needs this many everywhere
    int kv_pages = 0;   // pages that start free: the first steps of the caches (the layers share `pages`)
};

struct LayerSlotSpec {
    size_t stride = 0;
    int max_slots = 0;
    int min_slots = 1;
    int pages = 0;
};

class SlotPool {
public:
    // False (nothing held) where the card has no pages that move or the pages do not hold min_slots in every layer
    bool init(int device, const SlotPoolShape& shape);
    // Per-layer variant for uneven MoE models (each layer has its own record stride, slot bounds, and page count)
    bool init_uneven(int device, int kv_pages, const std::vector<LayerSlotSpec>& specs);
    bool active() const { return active_; }
    uint8_t* base(size_t layer) const { return pool_.base(range_[layer]); }
    int slots(size_t layer) const;
    size_t stride() const { return strides_.empty() ? 0 : strides_[0]; }
    int pages_of(size_t layer) const { return pool_.books_const().mapped(range_[layer]); }
    CudaPagePool& pages() { return pool_; }
    int layers() const { return static_cast<int>(range_.size()); }
    int range_of(size_t layer) const { return range_[layer]; }
    int home_pages(size_t layer) const { return home_[layer]; }
    size_t total_bytes() const { return static_cast<size_t>(pool_.pages()) * pool_.granule(); }
    // Pages the layers can still give: what the growth of a cache may take
    std::vector<int> pages_now() const;
    std::vector<int> least_now() const { return least_pages_; }

private:
    CudaPagePool pool_;
    std::vector<int> range_;
    std::vector<size_t> strides_;
    std::vector<int> least_pages_;
    std::vector<int> home_;
    std::vector<int> max_slots_;
    bool active_ = false;
};

}  // namespace tona::cuda
