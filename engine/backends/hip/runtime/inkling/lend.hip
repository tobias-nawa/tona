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
#include "backends/hip/platform/guarded_copy.h"
#include "backends/hip/runtime/inkling/backend.h"
#include "backends/hip/runtime/inkling/device_arena.h"
#include "backends/hip/runtime/inkling/forward.h"
#include "base/stall.h"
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
    kv_state_ = std::make_unique<backend::StateBlock>(total * sizeof(float));
}

// One plane (K, V or the int8 rows of a global visit) and the padding after it; the plane keeps the rows below the
// position of each conversation, the padding is rewritten by nobody
float* Forward::kv_carve(size_t floats) {
    const size_t extent = slice_floats(floats);
    if (!kv_block_ || kv_carved_floats_ + extent > kv_block_floats_)
        throw std::logic_error("inkling: KV block overrun");
    float* p = kv_block_ + kv_carved_floats_;
    const size_t at = kv_carved_floats_ * sizeof(float), bytes = floats * sizeof(float);
    const size_t row = kv8_ ? kv8_row() : kv_cells() * sizeof(_Float16);
    const std::string name = "plane" + std::to_string(kv_planes_++);
    kv_state_->add({name, at, bytes, backend::StateRule::RowsPrefix, bytes, row});
    if (extent * sizeof(float) > bytes)
        kv_state_->add({name + ".pad", at + bytes, extent * sizeof(float) - bytes, backend::StateRule::Scratch});
    kv_carved_floats_ += extent;
    return p;
}

size_t Forward::kv_saved_bytes(const std::vector<backend::RowSpan>& live) const {
    return kv_state_ ? kv_state_->saved_bytes(live) : 0;
}

namespace {
std::vector<GuardedCopy::Region> block_regions(const backend::StateBlock& state, uint8_t* block, uint8_t* host,
                                               const std::vector<backend::RowSpan>& live) {
    std::vector<GuardedCopy::Region> out;
    for (const backend::StateBlock::Run& r : state.runs(live)) {
        out.push_back({host, block + r.offset, r.bytes});
        host += r.bytes;
    }
    return out;
}
}  // namespace

void Forward::kv_block_save(uint8_t* host, const std::vector<backend::RowSpan>& live) {
    GuardedCopy& gc = GuardedCopy::get();
    if (!gc.wait_idle({nullptr}, backend::STREAM_IDLE_S, nullptr))
        throw backend::CopyStalled("Inkling: KV block save stalled");
    const auto regions = block_regions(*kv_state_, reinterpret_cast<uint8_t*>(kv_block_), host, live);
    if (!gc.to_host(regions, [] {})) throw backend::CopyStalled("Inkling: KV block save stalled");
}

void Forward::kv_block_load(const uint8_t* host, const std::vector<backend::RowSpan>& live) {
    GuardedCopy& gc = GuardedCopy::get();
    if (!gc.wait_idle({nullptr}, backend::STREAM_IDLE_S, nullptr))
        throw backend::CopyStalled("Inkling: KV block load stalled");
    const auto regions =
        block_regions(*kv_state_, reinterpret_cast<uint8_t*>(kv_block_), const_cast<uint8_t*>(host), live);
    if (!gc.to_device(regions, [] {})) throw backend::CopyStalled("Inkling: KV block load stalled");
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
std::vector<backend::RowSpan> Backend::live_rows() const {
    std::vector<backend::RowSpan> live;
    for (int s = 0; s < kSlots; s++) {
        const backend::KvSeg* seg = rs_.active(s) ? rs_.regions().find(s) : nullptr;
        const size_t n = slots_[(size_t)s].tokens.size();
        if (seg && n > 0) live.push_back({static_cast<size_t>(seg->row0), n});
    }
    return live;
}

void* Backend::lend_scratch(size_t bytes) {
    if (bytes == 0 || bytes > fwd_->kv_block_bytes() || lend_capacity() == 0) return nullptr;
    const std::vector<backend::RowSpan> live = live_rows();
    const size_t need = fwd_->kv_saved_bytes(live);
    if (static_cast<int64_t>(need) > backend::host_room_now(backend::free_ram_bytes()).leave_floor) return nullptr;
    try {
        parked_.assign(need, 0);
        fwd_->kv_block_save(parked_.data(), live);
    } catch (const std::exception&) {
        parked_ = {};
        return nullptr;
    }
    void* p = loan_.lend(bytes, fwd_->kv_block(), fwd_->kv_block_bytes(), [] {});
    if (!p) parked_ = {};
    return p;
}

// The rows go back to the places they came from. A copy that fails leaves the conversations without a cache: their rows
// are released and the server reads them again from their prompts, never from rows that are not their own.
void Backend::return_scratch() {
    const std::vector<backend::RowSpan> live = live_rows();
    fwd_->kv_block_clear();
    try {
        fwd_->kv_block_load(parked_.data(), live);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Inkling: the rows did not come back (%s): the conversations start over\n", e.what());
        for (int s = 0; s < kSlots; s++) rs_.deactivate(s);
    }
    parked_ = {};
    loan_.give_back();
}

}  // namespace tona::gpu::inkling
