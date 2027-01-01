// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// One record per expert slot (#1638): the gate, up and down matrices of an expert side by side, so the three share the
// stride and a layer's slots fill whole pages. Kernels read an expert at base + slot * stride + row * row_bytes, so a
// matrix of the record is the layer's base plus its offset, with the record's size as stride. Each part starts at a
// multiple of `align` (the 16-byte vector loads of the dense kernels,
// backends/cuda/kernels/matvec/matvec_dense_fast.h), so a record is as aligned as the three parts were apart.
#pragma once

#include <array>
#include <cstddef>

namespace tona::backend {

// 128-bit (16-byte) vector loads in dense matvec kernels (backends/cuda/kernels/matvec/matvec_dense_fast.h).
inline constexpr size_t kSlotRecordAlign = 16;

struct SlotRecord {
    std::array<size_t, 3> offset{};  // of gate, up, down in the record
    std::array<size_t, 3> bytes{};   // of each matrix of one expert
    size_t stride = 0;               // the record: where the next slot starts
};

constexpr size_t align_up(size_t v, size_t a) { return a == 0 ? v : (v + a - 1) / a * a; }

constexpr SlotRecord make_slot_record(size_t gate, size_t up, size_t down, size_t align) {
    SlotRecord r;
    r.bytes = {gate, up, down};
    size_t at = 0;
    for (size_t i = 0; i < 3; ++i) {
        r.offset[i] = at;
        at = align_up(at + r.bytes[i], align);
    }
    r.stride = at;
    return r;
}

}  // namespace tona::backend
