// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host primitives for Stage 2b dynamic KV memory:
// 1. Geometric stepped sizing (16K -> 32K -> 64K -> 128K -> 256K) and row-major prefix copy math for RAM KV buffers
//    across all supported architectures (qwen4exp, qwen35moe, nemotron_h).
// 2. Monotonic virtual-address arena state machine built on VaLedger (avoiding ROCm/TheRock #8744 stale TLB writes on
//    remapped VA ranges) for chunked VMM VRAM KV and indexer pool buffers.
// No HIP headers so unit tests cover the full state machine without a GPU.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <vector>

#include "core/memory/va_ledger.h"

namespace tona::backend {

constexpr int64_t kDefaultKvStepInit = 16384;

// Initial cell count for a stepped buffer: min(max_cells, init_step), or max_cells when stepping is disabled.
inline int64_t kv_step_init(int64_t max_cells, int64_t init_step = kDefaultKvStepInit) {
    if (max_cells <= 0) return 0;
    if (init_step <= 0) return max_cells;
    return std::min(max_cells, init_step);
}

// Geometric growth step (init -> 2*init -> ... -> max_cells). Returns cur_cells unchanged when needed_cells <=
// cur_cells.
inline int64_t kv_next_step(int64_t cur_cells, int64_t needed_cells, int64_t max_cells,
                            int64_t init_step = kDefaultKvStepInit) {
    if (max_cells <= 0) return 0;
    if (needed_cells <= cur_cells) return cur_cells;
    const int64_t target = std::min(needed_cells, max_cells);
    int64_t cap = cur_cells > 0 ? cur_cells : kv_step_init(max_cells, init_step);
    while (cap < target && cap < max_cells) cap = cap > max_cells / 2 ? max_cells : cap * 2;
    return std::min(cap, max_cells);
}

// Read-only form of the growth of a KV that allocates in steps (the CUDA runners, ensure_seq_kv and its twins): the
// VRAM bytes a conversation holding `cur_cap` cells needs at once to hold `needed_pos` positions. The first `hot` cells
// of each of `layers` attention layers lie in VRAM (k_one and v_one bytes per cell), the rest is pinned RAM and takes
// none. The layers grow one plane at a time, so the old plane of one layer lives beside the new ones (the peak of
// kv_growth_peak_cells). Positions past max_ctx count as max_ctx; positions inside the cells held need nothing.
struct KvGrowTerms {
    int64_t cur_cap = 0, hot = 0, max_ctx = 0, init_step = kDefaultKvStepInit;
    int layers = 0;
    size_t k_one = 0, v_one = 0;
    int old_planes =
        1;  // old planes alive beside the new ones: 1 when the layers grow one by one, all when in one buffer
};

// cur_cap 0 is a slot that holds nothing yet: it takes its first step (init_step cells) and then grows to the cells it
// needs, so the bytes of the first step count in full and its planes live beside the new ones while they are copied.
inline size_t kv_grow_vram_bytes(const KvGrowTerms& t, int64_t needed_pos) {
    if (t.layers <= 0) return 0;
    const bool cold = t.cur_cap <= 0;
    if (!cold && needed_pos <= t.cur_cap) return 0;
    const int64_t start = cold ? kv_step_init(t.max_ctx, t.init_step) : t.cur_cap;
    const int64_t want = std::min(needed_pos, t.max_ctx);
    const int64_t next = want > start ? kv_next_step(start, want, t.max_ctx, t.init_step) : start;
    const int64_t old_cells = std::min(start, t.hot), new_cells = std::min(next, t.hot);
    const size_t layers = static_cast<size_t>(t.layers), cell = t.k_one + t.v_one;
    const size_t grown = new_cells > old_cells ? static_cast<size_t>(new_cells - old_cells) : 0;
    const size_t old_alive =
        grown > 0 ? static_cast<size_t>(t.old_planes) * static_cast<size_t>(old_cells) * std::max(t.k_one, t.v_one) : 0;
    if (cold) return layers * static_cast<size_t>(old_cells) * cell + layers * grown * cell + old_alive;
    return layers * grown * cell + old_alive;
}

// Whether `need` bytes are free. `free_now` (a driver call) is asked only when something is needed at all.
template <class FreeNow>
bool kv_bytes_fit(size_t need, FreeNow&& free_now) {
    return need == 0 || static_cast<size_t>(free_now()) >= need;
}

// The most cells one plane holds just before it is replaced in the growth up to max_cells: the old plane that lives
// next to the new one while it is copied. A planner adds this many cells of one plane to the final size; the sum is the
// highest the buffer needs at once when it grows plane by plane (kv_growth_peak_cells is the one function the plan
// and the engine's growth share; test_cuda_kv_realloc walks every step).
inline int64_t kv_growth_peak_cells(int64_t max_cells, int64_t init_step = kDefaultKvStepInit) {
    if (max_cells <= 0) return 0;
    int64_t cap = kv_step_init(max_cells, init_step), peak = 0;
    while (cap < max_cells) {
        peak = std::max(peak, cap);
        cap = kv_next_step(cap, cap + 1, max_cells, init_step);
    }
    return peak;
}

// Inputs for computing the active KV prefix [0..live_kv_pos) that must survive dynamic KV reallocation.
struct KvLivePosInput {
    int64_t pos = 0;       // committed target sequence position
    int64_t snap_pos = 0;  // save_state() snapshot position (live only when snap_valid is true)
    bool snap_valid = false;
    bool mtp_active = false;  // true when the MTP head shares the dynamically grown KV buffers
    int64_t mtp_pos = 0;      // first position of the last MTP pass (MtpTrack::pos)
    int mtp_nb = 0;           // width of the last MTP pass (MtpTrack::nb); <= 0 means no active pass
};

// Highest live KV position across committed tokens, an active save_state() checkpoint, and an active MTP head pass.
inline int64_t live_kv_pos(const KvLivePosInput& in) {
    int64_t live = std::max<int64_t>(0, in.pos);
    if (in.snap_valid) live = std::max(live, in.snap_pos);
    if (in.mtp_active && in.mtp_nb > 0 && in.mtp_pos >= 0) {
        live = std::max(live, in.mtp_pos + static_cast<int64_t>(in.mtp_nb));
    }
    return live;
}

// Row-major cell geometry of one dynamic KV or indexer pool buffer.
// - Full/hot KV: token_offset = 0, tokens_per_cell = 1, extra_cells = 0, cell_bytes = kv_row
// - Split cold KV: token_offset = hot, tokens_per_cell = 1, extra_cells = 0, cell_bytes = kv_row
// - QSA indexer pool: token_offset = 0, tokens_per_cell = idx_block, extra_cells = 1, cell_bytes = idx_dim * 4
struct KvBufGeo {
    size_t cell_bytes = 0;
    int64_t max_cells = 0;
    int64_t token_offset = 0;
    int64_t tokens_per_cell = 1;
    int64_t extra_cells = 0;

    bool active() const { return cell_bytes > 0 && max_cells > 0 && tokens_per_cell > 0; }

    // Number of cells required to store token positions [0 .. needed_pos).
    int64_t cells_for_pos(int64_t needed_pos) const {
        if (!active() || needed_pos <= token_offset) return 0;
        const int64_t rel = needed_pos - token_offset;
        const int64_t c = rel / tokens_per_cell + extra_cells;
        return std::min(c, max_cells);
    }

    size_t bytes_for_cells(int64_t cells) const {
        if (!active() || cells <= 0) return 0;
        return (size_t)std::min(cells, max_cells) * cell_bytes;
    }

    // Active prefix bytes [0 .. live_pos) present inside an existing buffer of old_cap_cells.
    size_t prefix_copy_bytes(int64_t live_pos, int64_t old_cap_cells) const {
        if (!active() || old_cap_cells <= 0) return 0;
        const int64_t live = std::min(cells_for_pos(live_pos), old_cap_cells);
        return bytes_for_cells(live);
    }
};

// Copy the active token prefix [0 .. live_pos) from an old stepped host buffer to a new larger one.
inline size_t kv_copy_prefix(uint8_t* dst, const uint8_t* src, const KvBufGeo& geo, int64_t live_pos,
                             int64_t old_cap_cells) {
    const size_t n = geo.prefix_copy_bytes(live_pos, old_cap_cells);
    if (n > 0 && dst && src) std::memcpy(dst, src, n);
    return n;
}

// One granule-aligned physical chunk mapped at a monotonic VA inside a VmmArenaState.
struct VmmChunkSpec {
    uint64_t va = 0;
    size_t bytes = 0;
};

// Per-buffer VA reservation and monotonic tail-commit record.
struct VmmRegion {
    uint64_t base = 0;
    size_t reserved = 0;
    size_t committed = 0;
    std::vector<VmmChunkSpec> chunks;
    bool valid() const { return base != 0 && reserved > 0; }
};

// Pure state machine for a monotonic VA arena backed by granule-sized VMM physical chunks.
// Unmapped ranges are permanently marked dead in VaLedger and never reused (ROCm/TheRock #8744).
class VmmArenaState {
public:
    void init(uint64_t base, size_t total_bytes, size_t granule, size_t budget_bytes = SIZE_MAX) {
        base_ = base;
        granule_ = granule;
        end_ = base + (granule > 0 ? total_bytes / granule * granule : 0);
        cursor_ = base_;
        budget_bytes_ = budget_bytes;
        committed_total_ = 0;
        ledger_ = VaLedger{};
    }

    bool ready() const { return base_ != 0 && granule_ > 0 && end_ > base_; }
    size_t granule() const { return granule_; }
    size_t committed_total() const { return committed_total_; }
    size_t budget_bytes() const { return budget_bytes_; }
    size_t va_remaining() const { return end_ > cursor_ ? (size_t)(end_ - cursor_) : 0; }
    uint64_t refused() const { return ledger_.refused(); }
    size_t live_chunks() const { return ledger_.live_count(); }
    bool is_live(uint64_t addr, size_t bytes) const { return ledger_.is_live(addr, bytes); }

    size_t round_up(size_t bytes) const {
        if (bytes == 0 || granule_ == 0) return 0;
        const size_t rem = bytes % granule_;
        return rem == 0 ? bytes : bytes + (granule_ - rem);
    }

    // Carve a fresh monotonic VA slice for a buffer of up to max_bytes. Empty VmmRegion if VA is exhausted.
    VmmRegion reserve_region(size_t max_bytes) {
        if (!ready() || max_bytes == 0) return {};
        const size_t res = round_up(max_bytes);
        if (res == 0 || res > va_remaining()) return {};
        VmmRegion r;
        r.base = cursor_;
        r.reserved = res;
        cursor_ += res;
        return r;
    }

    // Plan monotonic granule-sized tail commits to cover target_bytes. Returns false (leaving state unchanged) if
    // budget is exceeded or VaLedger refuses any range.
    bool plan_commit(VmmRegion& r, size_t target_bytes, std::vector<VmmChunkSpec>& added) {
        added.clear();
        if (!ready() || !r.valid()) return false;
        const size_t want = std::min(r.reserved, round_up(target_bytes));
        if (want <= r.committed) return true;
        const size_t delta = want - r.committed;
        if (delta > budget_bytes_ || committed_total_ > budget_bytes_ - delta) return false;
        for (size_t off = r.committed; off < want; off += granule_) {
            const VmmChunkSpec c{r.base + off, granule_};
            if (!ledger_.map(c.va, c.bytes)) {
                for (const VmmChunkSpec& prev : added) ledger_.unmap(prev.va);
                added.clear();
                return false;
            }
            added.push_back(c);
        }
        r.chunks.insert(r.chunks.end(), added.begin(), added.end());
        r.committed = want;
        committed_total_ += delta;
        return true;
    }

    // Roll back trailing chunks from a failed GPU commit: marks them permanently dead in VaLedger so they are never
    // remapped and deducts their bytes from committed_total_.
    void abort_tail(VmmRegion& r, size_t failed_count) {
        const size_t n = std::min(failed_count, r.chunks.size());
        for (size_t i = 0; i < n; i++) {
            const VmmChunkSpec c = r.chunks.back();
            r.chunks.pop_back();
            ledger_.unmap(c.va);
            r.committed = r.committed >= c.bytes ? r.committed - c.bytes : 0;
            committed_total_ = committed_total_ >= c.bytes ? committed_total_ - c.bytes : 0;
        }
    }

    // Mark all mapped chunks of r dead in VaLedger and return them for unmap/release. The VA slice is never reused.
    size_t release_region(VmmRegion& r, std::vector<VmmChunkSpec>& freed) {
        freed = std::move(r.chunks);
        r.chunks.clear();
        size_t bytes = 0;
        for (const VmmChunkSpec& c : freed) {
            ledger_.unmap(c.va);
            bytes += c.bytes;
        }
        committed_total_ = committed_total_ >= bytes ? committed_total_ - bytes : 0;
        r.base = 0;
        r.reserved = 0;
        r.committed = 0;
        return bytes;
    }

private:
    uint64_t base_ = 0;
    uint64_t end_ = 0;
    uint64_t cursor_ = 0;
    size_t granule_ = 0;
    size_t budget_bytes_ = SIZE_MAX;
    size_t committed_total_ = 0;
    VaLedger ledger_;
};

// Backend::kv_reserve for a KV that grows in steps: runs `grow` between passes, where a failed allocation is not an
// error of the running pass. `fits` tells whether the wanted positions are in the KV; a throw from `grow` (out of
// memory) is swallowed because the KV keeps what it had (kv_realloc.h, mega_kv_dyn.cpp). The caller then ends the
// answer as "length" or refuses the request before it starts, and the conversation stays intact.
template <class Fits, class Grow>
bool kv_try_reserve(Fits&& fits, Grow&& grow) {
    if (fits()) return true;
    try {
        grow();
    } catch (const std::exception&) {
        return fits();
    }
    return fits();
}

// After a kv_reserve that failed for the current slot: the other slot whose leaving gives back the most of the memory
// that ran short (bytes per slot; 0 for a slot that gives nothing back, which is never named: a reset slot keeps its
// first step, so naming it again would loop). -1: none. Without it a conversation that cannot grow ends as "length"
// while another conversation sits on the memory it needs.
inline int kv_blocker_slot(const std::vector<size_t>& bytes_per_slot, int current) {
    int best = -1;
    for (int s = 0; s < static_cast<int>(bytes_per_slot.size()); s++)
        if (s != current && bytes_per_slot[static_cast<size_t>(s)] > 0 &&
            (best < 0 || bytes_per_slot[static_cast<size_t>(s)] > bytes_per_slot[static_cast<size_t>(best)]))
            best = s;
    return best;
}

}  // namespace tona::backend
