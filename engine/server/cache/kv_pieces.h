// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The KV rows of a checkpoint as planes and the loop that writes them piece by piece (checkpoint_file.cpp).
#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "server/cache/new_file.h"
#include "server/cache/piece_size.h"

namespace tona::server {

// The KV part of a checkpoint as planes of rows, in file order (HostSnap::kv is the planes one after another). `rows`
// returns the bytes of rows [row0, row0 + rows) of a plane: in `scratch` (room for max(piece_bytes, one row)) or in
// memory that stays valid until the next call. With piece_bytes == 0 every plane is read as one piece and no scratch
// exists (the whole snapshot is the case of one piece per plane).
struct KvPlane {
    size_t row_bytes = 0, rows = 0;
};
using KvRows = std::function<const uint8_t*(size_t plane, size_t row0, size_t rows, uint8_t* scratch)>;
struct KvPieces {
    std::vector<KvPlane> planes;
    KvRows rows;
    size_t piece_bytes = 0;
    // pause_s > 0: the piece follows the running mean rate (cache/piece_size.h), piece_bytes is ignored
    PieceLimits adaptive;
    double budget_s = 0;  // > 0: false once the file would take longer than this at the running mean rate
};

// The KV planes in file order, piece by piece. With adaptive limits the next piece is what the running mean rate over
// the file so far allows within the pause (cache/piece_size.h). false: cancelled between two pieces, or the file would
// take longer than kv.budget_s at that rate; a failed read throws.
inline bool put_planes(NewFile& out, const KvPieces& kv, const std::function<bool()>& cancel) {
    std::vector<uint8_t> scratch;
    const bool adaptive = kv.adaptive.pause_s > 0;
    size_t piece = adaptive ? kv.adaptive.min_bytes : kv.piece_bytes, total = 0, done = 0;
    for (const KvPlane& pl : kv.planes) total += pl.row_bytes * pl.rows;
    double busy = 0;  // seconds spent in reads and writes of pieces
    for (size_t p = 0; p < kv.planes.size(); ++p) {
        const KvPlane& pl = kv.planes[p];
        for (size_t row = 0; row < pl.rows && out.ok();) {
            if (cancel && cancel()) return false;
            const size_t per = piece ? std::max<size_t>(1, piece / pl.row_bytes) : pl.rows;
            const size_t n = std::min(per, pl.rows - row), bytes = n * pl.row_bytes;
            if (piece && scratch.size() < bytes) scratch.resize(bytes);
            const auto t0 = std::chrono::steady_clock::now();
            out.put(kv.rows(p, row, n, scratch.data()), bytes);
            busy += std::max(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), 1e-9);
            done += bytes, row += n;
            if (kv.budget_s > 0 && busy * static_cast<double>(total) / static_cast<double>(done) > kv.budget_s)
                return false;
            if (adaptive) piece = next_piece_bytes(static_cast<double>(done) / busy, kv.adaptive);
        }
    }
    return true;
}

}  // namespace tona::server
