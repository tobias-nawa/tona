// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Where a prompt chunk keeps the copy of its slot's rings, so that a stop inside the chunk can put them back: in the
// rows of the global visits behind the chunk's end. The prompt reserved them (ensure_kv to its end) and no pass reads
// them before a later chunk writes them, so the copy needs no memory of its own and is gone with the next chunk.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace tona::metal::ink {

// One contiguous copy: `bytes` of ring buffer `ring` from `ring_off` to global buffer `global` at `global_off`
struct BackupPiece {
    uint32_t ring = 0, global = 0;
    uint64_t ring_off = 0, global_off = 0, bytes = 0;
};

// The pieces that put rings of ring_bytes[i] each into rows [free_row, cap) of the n_global buffers (`stride` bytes
// per row and visit), filled buffer by buffer; empty when those rows do not hold all of them. Every offset is a
// multiple of 4 when the sizes and the stride are (the blit rule of macOS).
inline std::vector<BackupPiece> backup_plan(const std::vector<uint64_t>& ring_bytes, uint32_t n_global, uint64_t stride,
                                            int64_t free_row, int64_t cap) {
    if (n_global == 0 || stride == 0 || free_row < 0 || free_row >= cap) return {};
    const uint64_t start = static_cast<uint64_t>(free_row) * stride, end = static_cast<uint64_t>(cap) * stride;
    std::vector<BackupPiece> out;
    uint32_t g = 0;
    uint64_t at = start;
    for (uint32_t r = 0; r < ring_bytes.size(); r++) {
        for (uint64_t off = 0; off < ring_bytes[r];) {
            if (g == n_global) return {};
            const uint64_t n = std::min(ring_bytes[r] - off, end - at);
            out.push_back({r, g, off, at, n});
            off += n, at += n;
            if (at == end) g++, at = start;
        }
    }
    return out;
}

// Visits per command buffer of a stoppable chunk: as many as fit in `budget_s` at `visit_s` GPU seconds each, at least
// one, at most `most` (the grouping of an unstoppable chunk); one while the time of a visit is not known yet
inline uint32_t stop_group(double visit_s, double budget_s, uint32_t most) {
    if (visit_s <= 0) return 1;
    return static_cast<uint32_t>(std::clamp(budget_s / visit_s, 1.0, static_cast<double>(most)));
}

}  // namespace tona::metal::ink
