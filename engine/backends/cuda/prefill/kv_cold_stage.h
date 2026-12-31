// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Staging of the cold part of a KV cache during a prefill. The cold cells lie in mapped pinned host memory
// (kv_cold.h); a kernel that reads them reads over PCIe, and the sparse prefill attention reads the cells every token
// selects on its own, so a prompt pays the cold bytes once per token
// (research/measurements/2026-12-24-cold-prefill.md). A prefill that runs a layer over several chunks (layer-major
// sweeps) copies the cold range of that layer into a device scratch once, lets the kernels read and write the scratch
// with the same cell indexing as the host buffer, and copies the cells it wrote back when the layer is done. This
// header holds what does not need a card: which ranges move when, and the rule that nothing stays only in the scratch
// past the layer. The tests drive it with a fake device.
#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "backends/cuda/kv/kv_realloc.h"

namespace tona::cuda {

// Cells [lo, hi) of the cold range, counted from the cell `hot` on (cell index = absolute position)
struct ColdRange {
    int64_t lo = 0, hi = 0;
    bool empty() const { return hi <= lo; }
    int64_t cells() const { return empty() ? 0 : hi - lo; }
};

// What one layer of one sweep does with the scratch: `in` goes to the card before the first chunk (the cells of the
// earlier sweeps), `out` goes back after the last chunk (the cells this sweep wrote)
struct ColdStageStep {
    bool staged = false;
    ColdRange in, out;
    int64_t shortfall = 0;  // cells the sweep needs beyond the scratch; the layer then reads the host buffer as before
};

// The scratch holds `capacity` cells from `hot` on; the sweep covers positions [base_pos, base_pos + span)
inline ColdStageStep cold_stage_step(int64_t hot, int64_t capacity, int64_t base_pos, int64_t span) {
    ColdStageStep s;
    const int64_t end = base_pos + span;
    if (capacity <= 0 || end <= hot) return s;  // nothing of this sweep lies in the cold part
    const int64_t need = end - hot;
    if (need > capacity) {
        s.shortfall = need - capacity;
        return s;
    }
    s.staged = true;
    s.in = {hot, std::max(hot, base_pos)};
    s.out = {std::max(hot, base_pos), end};
    return s;
}

// The scratch of one layer at a time. `Dev` provides copy_in(range), copy_out(range) and sync(); the engine's device
// copies bytes of the host and device cold buffers, the test's fake keeps arrays.
class ColdStager {
public:
    ColdStager() = default;
    ColdStager(int64_t hot, int64_t capacity) : hot_(hot), capacity_(capacity) {}

    // The cache of the sequence being prefilled (the hot part is the sequence's); only between layers
    void configure(int64_t hot, int64_t capacity) {
        if (in_layer_) throw std::logic_error("cold KV staging: configured inside a layer");
        hot_ = hot, capacity_ = capacity;
    }
    int64_t capacity() const { return capacity_; }
    bool on() const { return capacity_ > 0; }
    // True between begin_layer and end_layer: the kernels write to the scratch, the host buffer is behind
    bool in_layer() const { return in_layer_; }
    // True until the copy back has completed: the host buffer is not yet the whole truth
    bool dirty() const { return in_layer_ || pending_sync_; }

    template <class Dev>
    ColdStageStep begin_layer(Dev& dev, int64_t base_pos, int64_t span) {
        // the copy back of the last layer may still be queued: the same stream orders it before this layer's copy in
        if (in_layer_) throw std::logic_error("cold KV staging: a layer starts while the last one has not ended");
        const ColdStageStep s = cold_stage_step(hot_, capacity_, base_pos, span);
        if (!s.staged) return s;
        if (!s.in.empty()) dev.copy_in(s.in);
        in_layer_ = true;
        out_ = s.out;
        return s;
    }

    // The layer is done: the cells it wrote go back to the host buffer. The copy is queued; barrier() completes it.
    template <class Dev>
    void end_layer(Dev& dev) {
        if (!in_layer_) return;
        if (!out_.empty()) dev.copy_out(out_);
        in_layer_ = false;
        pending_sync_ = true;
    }

    template <class Dev>
    void barrier(Dev& dev) {
        if (!pending_sync_) return;
        dev.sync();
        pending_sync_ = false;
    }

    // Where the host buffer must hold everything: before a hand-over to other conversations, a stash for a checkpoint,
    // a decode, or the end of a prefill. The engine calls barrier() first; a state that is still dirty is a bug.
    void require_clean(const char* where) const {
        if (dirty()) throw std::logic_error(std::string("cold KV staging: not flushed before ") + where);
    }

private:
    int64_t hot_ = 0, capacity_ = 0;
    bool in_layer_ = false, pending_sync_ = false;
    ColdRange out_;
};

// The scratch for a prompt of up to `max_ctx` cells with `hot` cells on the card, in cells; 0 where nothing is cold
inline int64_t cold_stage_cells(int64_t max_ctx, int64_t hot) {
    return std::max<int64_t>(0, max_ctx - std::max<int64_t>(0, hot));
}

// The scratch joins the pool the loan of the tail layers holds, if the loan (at most max_borrow layers of one_layer
// bytes) still covers the pool with it; then the pool and the borrowed layer count grow by it
inline bool loan_takes_stage(size_t stage_bytes, size_t one_layer, int max_borrow, size_t& pool_bytes,
                             int& borrow_layers) {
    if (one_layer == 0) return false;
    const int bl = static_cast<int>((pool_bytes + stage_bytes + one_layer - 1) / one_layer);
    if (bl > max_borrow) return false;
    pool_bytes += stage_bytes;
    borrow_layers = std::max(borrow_layers, bl);
    return true;
}

}  // namespace tona::cuda
