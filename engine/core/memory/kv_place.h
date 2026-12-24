// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Where the KV cache of the full-attention layers lives when it is split between VRAM and pinned RAM (backend-free
// math; the backend allocates, and its kernels read the host part in place).
// The decode attention reads every cached position of every attention layer once per pass: over PCIe from RAM
// (18 to 24 GB/s), from VRAM at the memory bandwidth. A VRAM budget therefore holds the first `hot` positions of ALL
// layers; positions from `hot` on live in pinned RAM. A context up to `hot` is entirely in VRAM, at any max_ctx
// (research/measurements/2026-11-20-kv-hot-head.md). The earlier split by layer left the contexts above 140K with
// some layers fully in RAM, and one layer in RAM costs 3.6 ms per pass at 64K against 0.3 ms in VRAM.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "models/kv_int8.h"

namespace tona::backend {

// What a model tells the planner: n_main buffers that follow the hot head (the attention layers of every sequence),
// n_mtp buffers that stay whole (the MTP layer), the position count and the bytes of one position of ONE buffer.
// Rings of sliding-window layers are fixed state and not part of this.
struct KvLayout {
    size_t n_main = 0;
    size_t n_mtp = 0;
    int64_t max_ctx = 0;
    size_t row = 0;
    size_t mtp_row = 0;  // bytes of one position of an MTP buffer when it differs from the main rows (0: the same)
    size_t mtp_bytes_per_cell() const { return mtp_row > 0 ? mtp_row : row; }
};

// How a backend sizes the VRAM share of the KV cache when nothing sets it: enough for `cover_cells` positions of every
// main buffer (and the whole MTP buffers), but at most `vram_share` of the VRAM free after the reserve.
struct KvPolicy {
    int64_t cover_cells = 0;
    double vram_share = 0.0;
};

// Ornith, Bolt and the Coder, on every backend: 128,000 cells (coding sessions reach 100K and more), at most 13.5 % of
// the VRAM that is free after the reserve. Measured at ctx 262144 (research/measurements/2026-11-20-kv-hot-head.md,
// block 4): fewer cells than the 182K of 2.4 GB win at 2K, 16K and 64K because the expert slots they free pay more
// (Ornith 1.8 GB, 130K cells: decode +2.2 / +3.2 / +1.8 % against 2.4 GB; 1.2 GB, 78K cells: +3.7 / +4.3 / +2.7 %, but
// its 128K point is not covered). The 13.5 % is the 1.8 GB of Ornith out of the 13.4 GB free there.
inline constexpr KvPolicy kOrnithFamilyKvPolicy{128000, 0.135};

// Bytes of one position of one attention layer, K and V together: F16 rows, and int8 rows with one F32 scale per 32
// values (the Ornith, Bolt and Coder cache on HIP; 1.125 bytes per value).
inline constexpr size_t kv_row_f16(size_t n_kv, size_t head_dim) { return n_kv * 2 * head_dim * 2; }
// The int8 row is defined once, in models/kv_int8.h, which the GPU kernels and the CPU oracle share
inline constexpr size_t kv_row_int8(size_t n_kv, size_t head_dim) {
    return static_cast<size_t>(tona::kv8::row_bytes(static_cast<int>(n_kv), static_cast<int>(head_dim)));
}

struct KvSplit {
    // Cells of every main attention layer in VRAM: 0 = all in RAM, >= max_ctx = all in VRAM, in between = split.
    // -1: not planned, the model follows its own rule (the HIP Coder).
    int64_t hot = -1;
    bool mtp_host = false;   // the MTP layer's cache (always whole: its attention runs at every draft step)
    double host_frac = 1.0;  // share of the KV bytes in RAM, for the pinned-RAM budget

    bool planned() const { return hot >= 0; }
    // Cells of buffer idx (the main layers in allocation order, then the MTP layer) that stay in VRAM
    int64_t cells_in_vram(size_t idx, size_t n_main, int64_t max_ctx) const {
        if (idx >= n_main) return mtp_host ? 0 : max_ctx;
        return std::min(hot, max_ctx);
    }
    // Positions every main layer reads from VRAM: the range a client can use at full speed
    int64_t fast_ctx(int64_t max_ctx) const { return hot < 0 ? max_ctx : std::min(hot, max_ctx); }
    // Pinned RAM the cold cells need
    size_t cold_bytes(const KvLayout& l) const {
        const int64_t hot_cells = std::clamp<int64_t>(hot, 0, l.max_ctx);
        const size_t main = l.n_main * static_cast<size_t>(l.max_ctx - hot_cells) * l.row;
        return main + (mtp_host ? l.n_mtp * static_cast<size_t>(l.max_ctx) * l.mtp_bytes_per_cell() : 0);
    }

    // The MTP layer first (a whole buffer, or RAM if the budget does not even hold it), then as many cells of the main
    // layers as the rest holds, rounded down to 256 cells. Fewer than min_cells is not worth the VRAM: all in RAM.
    static KvSplit plan(const KvLayout& l, size_t budget) {
        constexpr int64_t kMinCells = 2048;
        KvSplit p;
        const size_t buf = (size_t)l.max_ctx * l.row, mtp_buf = (size_t)l.max_ctx * l.mtp_bytes_per_cell();
        const size_t total = l.n_main * buf + l.n_mtp * mtp_buf;
        if (budget >= total || l.n_main == 0) {
            p.hot = l.max_ctx, p.host_frac = 0.0;
            return p;
        }
        p.mtp_host = l.n_mtp > 0 && budget < l.n_mtp * mtp_buf;
        const size_t left = p.mtp_host ? budget : budget - l.n_mtp * mtp_buf;
        int64_t cells = (int64_t)(left / l.n_main / l.row) / 256 * 256;
        p.hot = cells < kMinCells ? 0 : std::min(cells, l.max_ctx);
        const double in_vram =
            (double)l.n_main * (double)p.hot * (double)l.row + (p.mtp_host ? 0.0 : (double)l.n_mtp * mtp_buf);
        p.host_frac = 1.0 - in_vram / (double)total;
        return p;
    }

    // VRAM for the KV cache when nothing sets it: the policy's cover_cells of every main buffer and the whole MTP
    // buffers, capped at the policy's share of the VRAM that is free after the reserve.
    static size_t default_budget(const KvLayout& l, int64_t free_bytes, int64_t reserve_bytes, const KvPolicy& pol) {
        const size_t want = l.n_main * (size_t)std::min(pol.cover_cells, l.max_ctx) * l.row +
                            l.n_mtp * (size_t)l.max_ctx * l.mtp_bytes_per_cell();
        const size_t cap =
            (size_t)std::max<int64_t>(0, (int64_t)(pol.vram_share * (double)(free_bytes - reserve_bytes)));
        return std::min(want, cap);
    }

    // The head gives way to the experts: a budget never takes the memory that the slots of one token need
    // (min_slot_bytes = the slots of one pass across all layers, n_expert_used each). What is left above that minimum
    // is all the head may use; the rest of the cache goes to pinned RAM. 0 when not even the minimum fits: the slot
    // planner then reports the error with the numbers.
    static size_t keep_expert_minimum(size_t budget, int64_t free_bytes, int64_t reserve_bytes, size_t min_slot_bytes) {
        const int64_t room = free_bytes - reserve_bytes - static_cast<int64_t>(min_slot_bytes);
        return std::min(budget, static_cast<size_t>(std::max<int64_t>(0, room)));
    }
};

// The longest context whose cold cells fit `ram_bytes` of pinned RAM next to a hot head of `hot` cells, rounded down to
// 256 cells; `want` when it fits entirely. The cold part of an MTP layer in RAM is counted too.
inline int64_t max_ctx_for_cold_ram(const KvLayout& l, int64_t hot, size_t ram_bytes, int64_t want) {
    const size_t per_cell = l.n_main * l.row + (hot <= 0 ? l.n_mtp * l.mtp_bytes_per_cell() : 0);
    if (per_cell == 0) return want;
    const int64_t cold_cells = static_cast<int64_t>(ram_bytes / per_cell);
    return std::min<int64_t>(want, (std::max<int64_t>(0, hot) + cold_cells) / 256 * 256);
}

}  // namespace tona::backend
