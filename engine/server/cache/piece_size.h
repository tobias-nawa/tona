// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The size of the next piece of a checkpoint that is read and written in pieces. The engine thread does nothing else
// while a piece is copied and written, so a piece may take as long as a stream can wait without a visible stutter: one
// token interval at the current decode rate. Piece = that pause x the rate measured on the previous piece (bytes of
// the read and the write over their seconds, so it follows the disk and the copy path).
#pragma once

#include <algorithm>
#include <cstddef>

namespace tona::server {

struct PieceLimits {
    double pause_s = 0;    // allowed pause of the engine thread per piece; 0: pieces are fixed (KvPieces::piece_bytes)
    size_t min_bytes = 0;  // one row of every plane: the smallest piece that makes progress, also the first piece
    size_t max_bytes = 0;  // free RAM above the floor, less the head: the piece buffer must fit there
};

// Bytes that fit into the pause at `rate` (bytes per second, <= 0 or not measured: the smallest piece)
inline size_t next_piece_bytes(double rate, const PieceLimits& l) {
    if (!(rate > 0)) return l.min_bytes;
    const double want = rate * l.pause_s;
    return static_cast<size_t>(
        std::clamp(want, static_cast<double>(l.min_bytes), static_cast<double>(std::max(l.min_bytes, l.max_bytes))));
}

}  // namespace tona::server
