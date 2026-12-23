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

// How long a cancel of a file write may take to be seen: a write that can be cancelled goes in pieces of this many
// seconds at the floor rate of a copy (base/stall.h); 50 ms is below what a person notices after a key press
inline constexpr double kCancelLatencyS = 0.05;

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

// Time of one piece = fixed + bytes x per_byte: every piece pays a fixed cost (a device copy and its wait, the write
// call) that no pause shortens, so a pause below it must not pin the pieces at the smallest size (at 20 ms per piece
// and a 12 ms pause, pieces of one row ran at 16 MB/s where the disk does GB/s). Least squares over the pieces seen.
class PieceCost {
public:
    void add(size_t bytes, double secs) {
        const double b = static_cast<double>(bytes);
        ++n_, sb_ += b, st_ += secs, sbb_ += b * b, sbt_ += b * secs;
        if (n_ == 1) first_ = bytes;
        varies_ = varies_ || bytes != first_;
    }
    // Two different sizes seen and a sensible fit (a negative slope is noise)
    bool known() const { return varies_ && per_byte_s() > 0; }
    double per_byte_s() const {
        const double d = static_cast<double>(n_) * sbb_ - sb_ * sb_;
        return d > 0 ? (static_cast<double>(n_) * sbt_ - sb_ * st_) / d : 0;
    }
    double fixed_s() const { return n_ ? std::max(0.0, (st_ - per_byte_s() * sb_) / static_cast<double>(n_)) : 0; }
    size_t count() const { return n_; }

private:
    size_t n_ = 0, first_ = 0;
    double sb_ = 0, st_ = 0, sbb_ = 0, sbt_ = 0;
    bool varies_ = false;
};

// The size that keeps the fixed cost at most as large as the transfer: the time of a piece is the pause or twice the
// fixed cost, whichever is longer. Until the cost is known the pieces double (two sizes are needed to tell the two
// parts apart).
inline size_t next_piece_bytes(const PieceCost& cost, size_t last_bytes, const PieceLimits& l) {
    const double ceiling = static_cast<double>(std::max(l.min_bytes, l.max_bytes));
    if (!cost.known())
        return static_cast<size_t>(
            std::clamp(2.0 * static_cast<double>(last_bytes), static_cast<double>(l.min_bytes), ceiling));
    const double c = cost.fixed_s(), allowed = std::max(l.pause_s, 2 * c);
    return static_cast<size_t>(
        std::clamp((allowed - c) / cost.per_byte_s(), static_cast<double>(l.min_bytes), ceiling));
}

}  // namespace tona::server
