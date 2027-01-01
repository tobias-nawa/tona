// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The expert slots of the layers on pages of the pool (slot_pool.h).
#include "backends/cuda/vmm/slot_pool.h"

#include <algorithm>

#include "core/memory/page_split.h"

namespace tona::cuda {
namespace {

bool validate_slot_specs(int kv_pages, size_t granule, const std::vector<LayerSlotSpec>& specs, int& total_pages) {
    if (kv_pages < 0 || specs.empty() || granule == 0) return false;
    total_pages = kv_pages;
    for (const LayerSlotSpec& sp : specs) {
        if (sp.stride == 0 || sp.pages < 0 || sp.max_slots <= 0) return false;
        const int least =
            static_cast<int>((static_cast<size_t>(std::max(0, sp.min_slots)) * sp.stride + granule - 1) / granule);
        if (sp.pages < least) return false;
        total_pages += sp.pages;
    }
    return true;
}

}  // namespace

bool SlotPool::init(int device, const SlotPoolShape& shape) {
    if (active_ || shape.layers <= 0 || shape.record.stride == 0 || !CudaPagePool::supported(device)) return false;
    const size_t granule = CudaPagePool::granule_of(device);
    if (granule == 0) return false;
    const tona::backend::PageSplit split =
        tona::backend::split_pages(shape.pages, shape.layers, shape.record.stride, granule, shape.min_slots);
    if (split.pages.empty()) return false;
    std::vector<LayerSlotSpec> specs;
    specs.reserve(static_cast<size_t>(shape.layers));
    for (int l = 0; l < shape.layers; ++l)
        specs.push_back({shape.record.stride, shape.max_slots, shape.min_slots, split.pages[static_cast<size_t>(l)]});
    return init_uneven(device, shape.kv_pages, specs);
}

bool SlotPool::init_uneven(int device, int kv_pages, const std::vector<LayerSlotSpec>& specs) {
    if (active_ || kv_pages < 0 || specs.empty() || !CudaPagePool::supported(device)) return false;
    const size_t granule = CudaPagePool::granule_of(device);
    int total_pages = 0;
    if (!validate_slot_specs(kv_pages, granule, specs, total_pages)) return false;
    if (!pool_.init(device, total_pages)) return false;
    auto fail = [&] {
        if (pool_.books().open()) {
            std::vector<tona::backend::PageOp> unused;
            pool_.books().rollback(0, unused);
        }
        pool_.reset();
        range_.clear();
        strides_.clear();
        least_pages_.clear();
        home_.clear();
        max_slots_.clear();
        return false;
    };
    std::vector<tona::backend::PageOp> ops;
    for (const LayerSlotSpec& sp : specs) {
        const int range_pages = std::max(
            sp.pages, static_cast<int>((static_cast<size_t>(sp.max_slots) * sp.stride + granule - 1) / granule));
        const int r = pool_.add_range(range_pages);
        if (r < 0 || !pool_.books().take(r, sp.pages, ops)) return fail();
        range_.push_back(r);
        strides_.push_back(sp.stride);
        max_slots_.push_back(sp.max_slots);
        least_pages_.push_back(
            static_cast<int>((static_cast<size_t>(std::max(0, sp.min_slots)) * sp.stride + granule - 1) / granule));
        home_.push_back(sp.pages);
    }
    if (!pool_.run(ops)) return fail();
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
    return std::min(max_slots_[layer], static_cast<int>(bytes / strides_[layer]));
}

}  // namespace tona::cuda
