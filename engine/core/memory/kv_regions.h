// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Who holds which rows of the one KV buffer (#1638). A backend with one buffer per layer runs two conversations in it:
// the first grows up from row 0, the second starts at an aligned row in the free end and grows up from there, so a
// switch moves no KV rows. The page reader and any other user of the free end ask here too, so two owners never hold
// the same rows. Only the START of a region is aligned; the last region ends at the last row of the buffer, so a lone
// conversation has every row the plan gave (a total that is no multiple of the tile, or below it, loses nothing).
//
// Callers use place() and grow() only between passes: `used` must count the rows of a pass that is not committed yet
// (drafts), and a move or an eviction under a running pass would tear it. grow() may name an owner that is answering
// right now (Evict): then the owner that asks waits or is parked by the existing priority of the roles, and the victim
// is never dropped without its rows being kept (RAM or SSD, as a parked conversation). Pure host code: the row of a
// position is the region's `row0` plus the position, and the backend passes the plane pointer plus `row0` times the row
// bytes to its kernels, which index by position as before.
#pragma once

#include <algorithm>
#include <cstdint>
#include <format>
#include <optional>
#include <stdexcept>
#include <vector>

namespace tona::backend {

// A region starts at a multiple of this: the largest key tile of the attention kernels (64 rows, Ministral prefill) and
// two groups of the 32-value int4 blocks, so a tile of a region is a tile of the whole buffer
inline constexpr int64_t kRegionAlignRows = 64;

// One owner's rows [row0, row0 + rows), of which `used` are written
struct KvSeg {
    int64_t row0 = 0, rows = 0;
    int owner = -1;  // -1: free
    int64_t used = 0;
};

// A device-to-device move of `rows` rows from `from` down to `to` (to < from; ascending order is safe)
struct KvMove {
    int64_t from = 0, to = 0, rows = 0;
};

// What an owner that needs more rows than its region holds gets
struct KvGrow {
    enum Kind { Ok, Evict, Move, Full } kind = Ok;
    int victim = -1;  // Evict: the owner whose rows are in the way; release it and ask again
    KvMove move;      // Move: the owner's rows now start at move.to; copy them, then ask again
};

class KvRegions {
public:
    explicit KvRegions(int64_t total_rows, int64_t align = kRegionAlignRows)
        : total_(std::max<int64_t>(total_rows, 0)), align_(align), segs_{{0, total_, -1, 0}} {}

    int64_t total_rows() const { return total_; }
    const std::vector<KvSeg>& segments() const { return segs_; }
    const KvSeg* find(int owner) const {
        for (const KvSeg& s : segs_)
            if (s.owner == owner) return &s;
        return nullptr;
    }

    // The rows of a new owner: all of the largest free segment, else the upper half of the unused rows of the owner
    // that has most of them (the region then ends where the new one starts), so both keep about the same room.
    // nullopt: no room for a region of two tiles, or the owner is placed already.
    std::optional<KvSeg> place(int owner) {
        if (find(owner)) return std::nullopt;
        size_t best = segs_.size();
        for (size_t i = 0; i < segs_.size(); i++)
            if (segs_[i].owner < 0 && segs_[i].rows > 0 && (best == segs_.size() || segs_[i].rows > segs_[best].rows))
                best = i;
        if (best < segs_.size()) {
            segs_[best].owner = owner, segs_[best].used = 0;
            return segs_[best];
        }
        return split(owner);
    }

    // The owner leaves; its rows join a free neighbor
    void release(int owner) {
        for (KvSeg& s : segs_)
            if (s.owner == owner) s.owner = -1, s.used = 0;
        merge_free();
    }

    // The rows an owner has written; a count beyond its region is the fault of writing into another's rows
    void note_used(int owner, int64_t used) {
        const KvSeg& s = need(owner);
        if (used < 0 || used > s.rows) throw overrun(owner, used, s.rows);
        mut(owner).used = used;
    }

    // Before a pass of `n` positions from `pos`: it must end inside the region. Fails loudly, because a write across
    // the border would destroy the rows of the other conversation.
    void check_span(int owner, int64_t pos, int64_t n) const {
        const KvSeg& s = need(owner);
        if (pos < 0 || n < 0 || pos > s.rows || n > s.rows - pos) {
            const int64_t end = (pos >= 0 && n >= 0 && n > INT64_MAX - pos) ? INT64_MAX : pos + n;
            throw overrun(owner, end, s.rows);
        }
    }

    // The room for `need` rows of the owner: Ok, or the owner whose rows are in the way, or a move down to a free start
    KvGrow grow(int owner, int64_t need) {
        if (need > total_) return {KvGrow::Full, -1, {}};
        if (const KvGrow m = lone_to_front(owner); m.kind == KvGrow::Move) return m;
        for (;;) {
            const size_t i = index(owner);
            if (need <= segs_[i].rows) return {};
            if (i + 1 < segs_.size()) {
                if (segs_[i + 1].owner >= 0) return {KvGrow::Evict, segs_[i + 1].owner, {}};
                segs_[i].rows += segs_[i + 1].rows;
                segs_.erase(segs_.begin() + static_cast<ptrdiff_t>(i) + 1);
                continue;
            }
            if (i == 0) return {KvGrow::Full, -1, {}};
            if (segs_[i - 1].owner >= 0) return {KvGrow::Evict, segs_[i - 1].owner, {}};
            const KvMove m{segs_[i].row0, segs_[i - 1].row0, segs_[i].used};
            segs_[i - 1] = {segs_[i - 1].row0, segs_[i - 1].rows + segs_[i].rows, owner, segs_[i].used};
            segs_.erase(segs_.begin() + static_cast<ptrdiff_t>(i));
            return {KvGrow::Move, -1, m};
        }
    }

    // Would the owner get `need` rows (placed first if it has none)? Nothing changes: the question runs on a copy. A
    // move down to a free start counts as room, an owner whose rows are in the way does not.
    bool fits(int owner, int64_t need) const {
        KvRegions c = *this;
        if (!c.find(owner) && !c.place(owner)) return false;
        const KvGrow::Kind k = c.grow(owner, need).kind;
        return k == KvGrow::Ok || k == KvGrow::Move;
    }

private:
    int64_t total_, align_;
    std::vector<KvSeg> segs_;

    size_t index(int owner) const {
        for (size_t i = 0; i < segs_.size(); i++)
            if (segs_[i].owner == owner) return i;
        throw std::logic_error(std::format("kv regions: owner {} has no rows", owner));
    }
    // The only owner left in the buffer starts at row 0: a lone conversation always runs from the start of the buffer
    // (the first region start has the captured graphs and the same kernel arguments as a single conversation).
    // Move: copy the owner's rows down to row 0, then ask again.
    KvGrow lone_to_front(int owner) {
        size_t n_owned = 0;
        for (const KvSeg& s : segs_) n_owned += s.owner >= 0;
        const size_t i = index(owner);
        if (n_owned != 1 || i == 0) return {};
        const KvMove m{segs_[i].row0, segs_[0].row0, segs_[i].used};
        segs_.assign(1, {segs_[0].row0, total_ - segs_[0].row0, owner, segs_[i].used});
        return {KvGrow::Move, -1, m};
    }
    const KvSeg& need(int owner) const { return segs_[index(owner)]; }
    KvSeg& mut(int owner) { return segs_[index(owner)]; }
    static std::logic_error overrun(int owner, int64_t end, int64_t rows) {
        return std::logic_error(
            std::format("kv regions: owner {} reaches row {} of {}: that would write into the rows "
                        "of another conversation",
                        owner, end, rows));
    }

    // Free neighbors join; an owner takes the free rows above it (it grows upward), so free rows remain only in front
    // of an owner or as the whole buffer
    void merge_free() {
        for (size_t i = 0; i + 1 < segs_.size();) {
            if (segs_[i + 1].owner < 0) {
                segs_[i].rows += segs_[i + 1].rows;
                segs_.erase(segs_.begin() + static_cast<ptrdiff_t>(i) + 1);
            } else {
                i++;
            }
        }
    }

    // The upper half of the unused rows of the owner with most of them
    std::optional<KvSeg> split(int owner) {
        size_t donor = segs_.size();
        int64_t slack = 0;
        for (size_t i = 0; i < segs_.size(); i++)
            if (segs_[i].owner >= 0 && segs_[i].rows - segs_[i].used > slack)
                donor = i, slack = segs_[i].rows - segs_[i].used;
        if (donor == segs_.size()) return std::nullopt;
        KvSeg& d = segs_[donor];
        const int64_t start = d.row0 + d.used;
        const int64_t mid =
            start + slack / 2;  // the nearest tile to the middle of the unused rows, not below the used ones
        int64_t off = (mid + align_ / 2) / align_ * align_;
        if (off < start) off = (start + align_ - 1) / align_ * align_;
        const int64_t end = d.row0 + d.rows;
        if (off + 2 * align_ > end || off < start) return std::nullopt;  // a region of less than two tiles is of no use
        const KvSeg fresh{off, end - off, owner, 0};
        d.rows = off - d.row0;
        segs_.insert(segs_.begin() + static_cast<ptrdiff_t>(donor) + 1, fresh);
        return fresh;
    }
};

}  // namespace tona::backend
