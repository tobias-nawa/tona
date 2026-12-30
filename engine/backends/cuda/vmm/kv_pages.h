// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The KV cache of a sequence on pages of the pool (#1638): one reserved range per layer and tensor, mapped to the cells
// that the chat has reached, so a range's base never changes and growing it copies nothing. The pages come from the
// free list first, then from the expert slots of the last layers (core/memory/page_take.h); a layer that loses pages
// gets its LruCache shrunk by the caller's hook, and gets them back (regrow) when the cache gives pages up, e.g. at the
// end of the chat. All page moves run between two passes, after the compute and copy streams were synchronized
// (`quiesce`).
#pragma once

#include <cstddef>
#include <functional>
#include <vector>

#include "backends/cuda/vmm/slot_pool.h"

namespace tona::cuda {

struct KvRange {
    int id = -1;           // the range in the pool
    size_t max_bytes = 0;  // reserved
    size_t mapped = 0;     // bytes covered by mapped pages
};

class KvPages {
public:
    // `on_slots(layer, slots_now)`: the layer's slot count changed (the caller resizes its LruCache)
    KvPages(SlotPool& slots, std::function<void()> quiesce, std::function<void(size_t, int)> on_slots)
        : slots_(slots), quiesce_(std::move(quiesce)), on_slots_(std::move(on_slots)) {}

    KvRange reserve(size_t max_bytes);
    // The ranges of sequence slot `slot`: reserved the first time, then reused by every chat that takes the slot
    std::vector<KvRange>& ranges_for(size_t slot) {
        if (slot >= per_slot_.size()) per_slot_.resize(slot + 1);
        return per_slot_[slot];
    }
    uint8_t* base(const KvRange& r) const { return slots_.pages().base(r.id); }
    size_t granule() const { return slots_.pages().granule(); }

    // Map pages so that each range covers its wanted bytes (rounded up to the granule); one batch for all of them.
    // False, nothing changed, when the free pages and the slots above their least cannot give them.
    bool ensure(std::vector<KvRange*>& ranges, const std::vector<size_t>& bytes);
    // Unmap what lies beyond the wanted bytes of each range; the pages go to the free list, then back to the layers.
    // False when the pool is faulted or the driver batch failed.
    bool shrink(std::vector<KvRange*>& ranges, const std::vector<size_t>& bytes);
    // Free pages go back to the layers that lost pages, the first layer first
    void regrow();

private:
    std::vector<std::vector<KvRange>> per_slot_;
    SlotPool& slots_;
    std::function<void()> quiesce_;
    std::function<void(size_t, int)> on_slots_;
};

}  // namespace tona::cuda
