// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The KV rows of a checkpoint as planes and the loop that writes them piece by piece (checkpoint_file.cpp).
#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <utility>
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
    double budget_s = 0;  // > 0: false once the file would take longer than this (projected_s)
};

// The KV planes in file order, one piece per step(). With adaptive limits the next piece is what the running mean rate
// over the file so far allows within the pause (cache/piece_size.h). A failed read throws.
class PieceWriter {
public:
    explicit PieceWriter(KvPieces kv) : kv_(std::move(kv)) {
        piece_ = kv_.adaptive.pause_s > 0 ? kv_.adaptive.min_bytes : kv_.piece_bytes;
        for (const KvPlane& pl : kv_.planes) total_ += pl.row_bytes * pl.rows;
        skip_empty();
    }
    bool done() const { return plane_ >= kv_.planes.size(); }
    size_t written() const { return done_; }
    size_t total() const { return total_; }
    double busy_s() const { return busy_; }
    // What the budget rule saw: the time the whole file would take. The first piece carries the start of the read (a
    // wait for the device, a first allocation), so its time is kept apart and only the later pieces set the rate; with
    // one piece there is no rate and no verdict.
    double projected_s() const {
        if (first_bytes_ == 0 || done_ <= first_bytes_) return 0;
        const double rate = static_cast<double>(done_ - first_bytes_) / std::max(busy_ - first_busy_, 1e-9);
        return first_busy_ + static_cast<double>(total_ - first_bytes_) / rate;
    }
    double budget_s() const { return kv_.budget_s; }
    size_t pieces() const { return pieces_; }

    // One piece to `out`. false: the whole file would take longer than kv.budget_s (projected_s)
    bool step(NewFile& out) {
        const KvPlane& pl = kv_.planes[plane_];
        const size_t per = piece_ ? std::max<size_t>(1, piece_ / pl.row_bytes) : pl.rows;
        const size_t n = std::min(per, pl.rows - row_), bytes = n * pl.row_bytes;
        if (piece_ && scratch_.size() < bytes) scratch_.resize(bytes);
        const auto t0 = std::chrono::steady_clock::now();
        out.put(kv_.rows(plane_, row_, n, scratch_.data()), bytes);
        busy_ += std::max(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), 1e-9);
        done_ += bytes, row_ += n, ++pieces_;
        if (first_bytes_ == 0) first_bytes_ = done_, first_busy_ = busy_;
        skip_empty();
        if (kv_.budget_s > 0 && (busy_ > kv_.budget_s || projected_s() > kv_.budget_s)) return false;
        if (kv_.adaptive.pause_s > 0) piece_ = next_piece_bytes(static_cast<double>(done_) / busy_, kv_.adaptive);
        return true;
    }

private:
    void skip_empty() {
        while (plane_ < kv_.planes.size() && row_ >= kv_.planes[plane_].rows) ++plane_, row_ = 0;
    }
    KvPieces kv_;
    std::vector<uint8_t> scratch_;
    size_t plane_ = 0, row_ = 0, piece_ = 0, total_ = 0, done_ = 0;
    size_t first_bytes_ = 0, pieces_ = 0;
    double busy_ = 0, first_busy_ = 0;  // seconds spent in reads and writes of pieces, and in the first one
};

// All planes at once. false: cancelled between two pieces, or over the budget
inline bool put_planes(NewFile& out, const KvPieces& kv, const std::function<bool()>& cancel) {
    PieceWriter w(kv);
    while (!w.done() && out.ok()) {
        if (cancel && cancel()) return false;
        if (!w.step(out)) return false;
        out.release();
    }
    return true;
}

}  // namespace tona::server
