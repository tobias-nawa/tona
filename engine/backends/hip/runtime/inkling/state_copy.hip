// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The prompt-end state and the global KV rows of Inkling between the card and host memory (stash and restore of a
// conversation). All pieces of one transfer go through the pinned bounce ring of GuardedCopy in one pipeline (the DMA
// of the next chunk runs while the CPU copies the last one, on several threads) with a time limit per chunk, so a
// stash can no longer stand for good when the host runs short of memory
// (research/measurements/2026-11-01-stash-hang.md).
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "backends/hip/kernels/forward_util.h"
#include "backends/hip/platform/guarded_copy.h"
#include "backends/hip/platform/hip_device.h"
#include "backends/hip/runtime/inkling/dspark.h"
#include "backends/hip/runtime/inkling/forward.h"
#include "base/stall.h"
#include "models/kv_int8.h"

namespace tona::gpu::inkling {

namespace {

using Region = GuardedCopy::Region;

// The device is idle (the passes of the conversation ended), then the pieces cross in one pipeline. false from the
// copy: stalled and ended after `relief` gave host memory back; the caller's destination is then unusable.
void cross(bool to_host, const std::vector<Region>& regions, const GuardedCopy::Relief& relief, const char* what) {
    GuardedCopy& gc = GuardedCopy::get();
    if (!gc.wait_idle({nullptr}, backend::STREAM_IDLE_S, nullptr))
        throw backend::CopyStalled(std::string("Inkling: ") + what + " stalled");
    const bool ok = to_host ? gc.to_host(regions, relief) : gc.to_device(regions, relief);
    if (!ok) throw backend::CopyStalled(std::string("Inkling: ") + what + " copy stalled");
}

// One global slot: an int8 slot is one buffer of n8 bytes, an F16 slot is K then V of nb bytes each. The pointers are
// those of the conversation's region (Forward::kptr).
struct SlotPtrs {
    _Float16 *k, *v;
    uint8_t* k8;
};

void add_global_slot(const SlotPtrs& p, uint8_t*& host, size_t n8, size_t nb, std::vector<Region>& out) {
    auto add = [&](auto* dev, size_t n) {
        out.push_back({host, const_cast<void*>(static_cast<const void*>(dev)), n});
        host += n;
    };
    if (p.k8) {
        add(p.k8, n8);
    } else {
        add(p.k, nb);
        add(p.v, nb);
    }
}

}  // namespace

std::vector<Region> Forward::state_regions(uint8_t* host) const {
    std::vector<Region> out;
    const uint32_t n_core = h_.loop_end - h_.loop_start;
    const size_t hb = hist_floats_ * sizeof(float);
    const size_t ring_bytes = (h_.window + (size_t)chunk_) * (size_t)h_.n_head_kv * h_.head_dim * sizeof(_Float16);
    out.push_back({host, hist_, hb});
    host += hb;
    for (uint32_t slot = 0; slot < slots_.size(); slot++) {
        const uint32_t il = slot < h_.n_layer ? slot : h_.loop_start + (slot - h_.n_layer) % n_core;
        if (!h_.is_local(il)) continue;
        out.push_back({host, slots_[slot].K, ring_bytes});
        host += ring_bytes;
        out.push_back({host, slots_[slot].V, ring_bytes});
        host += ring_bytes;
    }
    if (dspark_) dspark_->state_regions(host, out);
    return out;
}

std::vector<Region> Forward::kv_regions(uint8_t* host, int64_t n_pos) const {
    if (n_pos > region_rows_) throw std::logic_error("Inkling: KV rows beyond the region of the conversation");
    std::vector<Region> out;
    const uint32_t n_core = h_.loop_end - h_.loop_start;
    const size_t nb = (size_t)n_pos * (size_t)h_.n_head_kv * h_.head_dim * sizeof(_Float16);
    const size_t n8 =
        (size_t)n_pos * (size_t)tona::kv8::row_bytes((int)h_.n_head_kv, (int)h_.head_dim, kv_row_format());
    for (uint32_t slot = 0; slot < slots_.size(); slot++) {
        const uint32_t il = slot < h_.n_layer ? slot : h_.loop_start + (slot - h_.n_layer) % n_core;
        const Slot& s = slots_[slot];
        if (!h_.is_local(il)) add_global_slot({kptr(s, false), vptr(s, false), k8ptr(s, false)}, host, n8, nb, out);
    }
    if (dspark_) dspark_->kv_regions(host, n_pos, out);
    return out;
}

void Forward::export_state(uint8_t* host, const GuardedCopy::Relief& relief) const {
    cross(true, state_regions(host), relief, "state export");
}

void Forward::import_state(const uint8_t* host) {
    cross(false, state_regions(const_cast<uint8_t*>(host)), [] {}, "state import");
}

void Forward::export_kv(uint8_t* host, int64_t n_pos, const GuardedCopy::Relief& relief) const {
    if (n_pos <= 0) return;
    cross(true, kv_regions(host, n_pos), relief, "KV export");
}

void Forward::import_kv(const uint8_t* host, int64_t n_pos) {
    if (n_pos <= 0) return;
    cross(false, kv_regions(const_cast<uint8_t*>(host), n_pos), [] {}, "KV import");
}

std::vector<std::pair<const uint8_t*, size_t>> Forward::kv_planes() const {
    std::vector<std::pair<const uint8_t*, size_t>> v;
    const uint32_t n_core = h_.loop_end - h_.loop_start;
    const size_t row = (size_t)h_.n_head_kv * h_.head_dim * sizeof(_Float16);
    const size_t row8 = (size_t)tona::kv8::row_bytes((int)h_.n_head_kv, (int)h_.head_dim, kv_row_format());
    for (uint32_t slot = 0; slot < slots_.size(); slot++) {
        const uint32_t il = slot < h_.n_layer ? slot : h_.loop_start + (slot - h_.n_layer) % n_core;
        if (h_.is_local(il)) continue;
        const Slot& s = slots_[slot];
        if (s.K8) {
            v.emplace_back(k8ptr(s, false), row8);
        } else {
            v.emplace_back(reinterpret_cast<const uint8_t*>(kptr(s, false)), row);
            v.emplace_back(reinterpret_cast<const uint8_t*>(vptr(s, false)), row);
        }
    }
    if (dspark_) dspark_->kv_planes(v);
    return v;
}

void Forward::export_kv_rows(size_t plane, size_t row0, size_t rows, uint8_t* host) const {
    const auto [dev, row] = kv_planes().at(plane);
    cross(true, {{host, const_cast<uint8_t*>(dev) + row0 * row, rows * row}}, [] {}, "KV rows export");
}

}  // namespace tona::gpu::inkling
