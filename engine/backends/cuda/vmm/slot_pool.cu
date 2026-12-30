// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The expert slots of the layers on pages of the pool (slot_pool.h).
#include <algorithm>

#include "backends/cuda/vmm/slot_pool.h"
#include "core/memory/page_split.h"

namespace tona::cuda {

bool SlotPool::init(int device, const SlotPoolShape& shape) {
    if (active_ || shape.layers <= 0 || shape.record.stride == 0 || !CudaPagePool::supported(device)) return false;
    if (!pool_.init(device, shape.pages + shape.kv_pages)) return false;
    stride_ = shape.record.stride;
    const tona::backend::PageSplit split =
        tona::backend::split_pages(shape.pages, shape.layers, stride_, pool_.granule(), shape.min_slots);
    if (split.pages.empty()) return false;
    const int range_pages =
        static_cast<int>((static_cast<size_t>(shape.max_slots) * stride_ + pool_.granule() - 1) / pool_.granule());
    std::vector<tona::backend::PageOp> ops;
    for (int l = 0; l < shape.layers; ++l) {
        const int r = pool_.add_range(std::max(range_pages, split.pages[static_cast<size_t>(l)]));
        if (r < 0 || !pool_.books().take(r, split.pages[static_cast<size_t>(l)], ops)) return false;
        range_.push_back(r);
    }
    max_slots_ = shape.max_slots;
    least_pages_ =
        static_cast<int>((static_cast<size_t>(shape.min_slots) * stride_ + pool_.granule() - 1) / pool_.granule());
    home_ = split.pages;
    if (!pool_.run(ops)) return false;
    active_ = true;
    return true;
}

std::vector<int> SlotPool::pages_now() const {
    std::vector<int> v;
    for (int r : range_) v.push_back(pool_.books_const().mapped(r));
    return v;
}

int SlotPool::slots(size_t layer) const {
    const size_t bytes = static_cast<size_t>(pages_of(layer)) * pool_.granule();
    return std::min(max_slots_, static_cast<int>(bytes / stride_));
}

}  // namespace tona::cuda
