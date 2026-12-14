// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Per-slot Stage-1 pool mask buffer table for Kolibri 1.1 prefill.
// Keeps each slot's persistent pool_mask isolated across mid-prefill layer yields (no HIP headers).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tona::gpu {

struct SlotPoolMaskEntry {
    std::shared_ptr<uint8_t> buf;
    size_t bytes = 0;
};

class SlotPoolMaskTable {
public:
    template <class SyncFn, class AllocFn, class FreeFn>
    uint8_t* ensure(int slot, size_t bytes, SyncFn&& sync_fn, AllocFn&& alloc_fn, FreeFn&& free_fn) {
        if (slot < 0) throw std::out_of_range("Kolibri1PfRes: negative slot index");
        if (bytes == 0) return nullptr;
        const size_t idx = static_cast<size_t>(slot);
        if (idx >= slots_.size()) slots_.resize(idx + 1);
        SlotPoolMaskEntry& entry = slots_[idx];
        if (entry.buf && entry.bytes >= bytes) return entry.buf.get();
        if (entry.buf) {
            sync_fn();
            entry.buf.reset();
            entry.bytes = 0;
        }
        uint8_t* p = alloc_fn(bytes);
        entry.buf = std::shared_ptr<uint8_t>(p, [fn = std::forward<FreeFn>(free_fn)](uint8_t* q) {
            if (q) fn(q);
        });
        entry.bytes = bytes;
        return p;
    }

    size_t slot_count() const { return slots_.size(); }

    size_t bytes_for(int slot) const {
        if (slot < 0 || static_cast<size_t>(slot) >= slots_.size()) return 0;
        return slots_[static_cast<size_t>(slot)].bytes;
    }

    void clear() { slots_.clear(); }

private:
    std::vector<SlotPoolMaskEntry> slots_;
};

}  // namespace tona::gpu
