// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The cache block of the global layers as scratch for the page reader (Backend::lend_scratch). The K and V planes of
// all global visits are slices of one device allocation that is never freed, so no address of a plane changes and the
// captured decode graphs stay valid. A loan copies the used rows of every resident conversation to host memory, hands
// the block out, and after the return clears it and copies the rows back to the same places. What lies above the used
// rows of a conversation is never read by a pass (a pass writes a row before it reads it), so the cleared bytes there
// match a conversation that never ran past them.
#include <algorithm>
#include <cstdio>
#include <exception>
#include <stdexcept>

#include "backends/hip/kernels/forward_util.h"
#include "backends/hip/runtime/inkling/backend.h"
#include "backends/hip/runtime/inkling/device_arena.h"
#include "backends/hip/runtime/inkling/forward.h"
#include "core/memory/budget.h"
#include "core/memory/host_leave.h"

namespace tona::gpu::inkling {

namespace {
size_t slice_floats(size_t floats) {
    const size_t bytes = floats * sizeof(float) + kMatvecReadPad;
    return (bytes + DeviceArena::kSliceAlign - 1) / DeviceArena::kSliceAlign * DeviceArena::kSliceAlign / sizeof(float);
}
}  // namespace

void Forward::carve_kv(int64_t max_ctx) {
    const size_t kv = kv_cells();
    const uint32_t n_core = h_.loop_end - h_.loop_start;
    size_t total = 0;
    for (uint32_t slot = 0; slot < h_.n_visits(); slot++) {
        const uint32_t il = slot < h_.n_layer ? slot : h_.loop_start + (slot - h_.n_layer) % n_core;
        if (h_.is_local(il)) continue;
        const size_t cells = static_cast<size_t>(max_ctx);
        total += kv8_ ? slice_floats(cells * kv8_row() / sizeof(float)) : 2 * slice_floats(cells * kv / 2);
    }
    kv_block_floats_ = total;
    kv_block_ = total ? alloc(total) : nullptr;
    kv_carved_floats_ = 0;
}

float* Forward::kv_carve(size_t floats) {
    const size_t extent = slice_floats(floats);
    if (!kv_block_ || kv_carved_floats_ + extent > kv_block_floats_)
        throw std::logic_error("inkling: KV block overrun");
    float* p = kv_block_ + kv_carved_floats_;
    kv_carved_floats_ += extent;
    return p;
}

void Forward::kv_block_clear() {
    if (kv_block_) HIPCHECK(hipMemset(kv_block_, 0, kv_block_floats_ * sizeof(float)));
}

size_t Backend::lend_capacity() const {
    for (const Slot& s : slots_)
        if (s.pending != 0) return 0;
    return fwd_->kv_block_bytes();
}

// The rows each resident conversation holds, in host memory; a copy that stalls or a host that has no room refuses the
// loan before anything of the device changed
void* Backend::lend_scratch(size_t bytes) {
    if (bytes == 0 || bytes > fwd_->kv_block_bytes() || lend_capacity() == 0) return nullptr;
    size_t need = 0;
    for (int s = 0; s < kSlots; s++)
        if (rs_.active(s)) need += slots_[(size_t)s].tokens.size() * kv_row_;
    if (static_cast<int64_t>(need) > backend::host_room_now(backend::free_ram_bytes()).leave_floor) return nullptr;
    const int cur = rs_.cur();
    try {
        for (int s = 0; s < kSlots; s++) {
            parked_[(size_t)s].clear();
            const int64_t n = rs_.active(s) ? static_cast<int64_t>(slots_[(size_t)s].tokens.size()) : 0;
            if (n <= 0) continue;
            rs_.use(s);
            parked_[(size_t)s].resize(static_cast<size_t>(n) * kv_row_);
            fwd_->export_kv(parked_[(size_t)s].data(), n, [] {});
        }
    } catch (const std::exception&) {
        for (auto& p : parked_) p = {};
        rs_.use(cur);
        return nullptr;
    }
    rs_.use(cur);
    void* p = loan_.lend(bytes, fwd_->kv_block(), fwd_->kv_block_bytes(), [] {});
    if (!p)
        for (auto& v : parked_) v = {};
    return p;
}

// The rows go back to the places they came from. A copy that fails leaves that conversation without a cache: its rows
// are released and the server reads it again from its prompt, never from rows that are not its own.
void Backend::return_scratch() {
    const int cur = rs_.cur();
    fwd_->kv_block_clear();
    for (int s = 0; s < kSlots; s++) {
        std::vector<uint8_t>& rows = parked_[(size_t)s];
        if (rows.empty()) continue;
        try {
            rs_.use(s);
            fwd_->import_kv(rows.data(), static_cast<int64_t>(slots_[(size_t)s].tokens.size()));
        } catch (const std::exception& e) {
            std::fprintf(stderr, "Inkling: the rows of slot %d did not come back (%s): the conversation starts over\n",
                         s, e.what());
            rs_.deactivate(s);
        }
        rows = {};
    }
    rs_.use(cur);
    loan_.give_back();
}

}  // namespace tona::gpu::inkling
