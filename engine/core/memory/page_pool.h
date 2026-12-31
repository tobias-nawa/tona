// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The books of a pool of device memory pages that several address ranges share (expert slots and cache of every layer,
// #1638). Each page is one allocation handle of the driver's granule, created once at the start; a page is in exactly
// one place: a range (mapped at its tail) or the free list. Moving a page between ranges unmaps and maps the SAME
// handle, so nothing is freed or created while the engine runs and nobody else can take the memory in between. The
// class only keeps the books and returns the driver calls to make; it holds no driver state, so a host test drives it
// without a card. Calls up to `commit` are one batch (a call that is refused changes nothing): `commit` when all calls
// were made, `rollback` with the number made when one failed or the pass was aborted, which returns the calls that undo
// the ones made and restores the books.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace tona::backend {

struct PageOp {
    enum Kind : uint8_t { Unmap, Map } kind = Unmap;
    int range = 0;
    int index = 0;   // the page's place in the range
    int handle = 0;  // the allocation handle, the same one for the unmap and the map of a move
};

class PagePool {
public:
    explicit PagePool(int pages) : free_(static_cast<size_t>(std::max(0, pages))) {
        for (size_t i = 0; i < free_.size(); ++i)
            free_[i] = static_cast<int>(free_.size() - 1 - i);  // handle 0 goes first
        total_ = static_cast<int>(free_.size());
    }

    // An address range of `max_pages` pages: reserved, with no page mapped. Returns its id.
    int add_range(int max_pages) {
        ranges_.emplace_back();
        caps_.push_back(std::max(0, max_pages));
        return static_cast<int>(ranges_.size()) - 1;
    }

    int total() const { return total_; }
    int free_pages() const { return static_cast<int>(free_.size()); }
    int mapped(int range) const { return static_cast<int>(ranges_[range].size()); }
    int capacity(int range) const { return caps_[range]; }
    int handle_at(int range, int index) const { return ranges_[range][index]; }
    bool open() const { return open_; }

    // `n` free pages go to the tail of `range`. False (nothing changed) when the pool or the range has no room.
    bool take(int range, int n, std::vector<PageOp>& ops) {
        if (n < 0 || n > free_pages() || mapped(range) + n > caps_[range]) return false;
        if (!open_) begin();
        for (int i = 0; i < n; ++i) {
            const int h = free_.back();
            free_.pop_back();
            ops.push_back({PageOp::Map, range, mapped(range), h});
            ranges_[range].push_back(h);
            pending_.push_back(ops.back());
        }
        return true;
    }

    // The last `n` pages of `range` go back to the free list (unmapped, not released)
    bool give(int range, int n, std::vector<PageOp>& ops) {
        if (n < 0 || n > mapped(range)) return false;
        if (!open_) begin();
        for (int i = 0; i < n; ++i) {
            const int idx = mapped(range) - 1;
            const int h = ranges_[range][idx];
            ops.push_back({PageOp::Unmap, range, idx, h});
            ranges_[range].pop_back();
            free_.push_back(h);
            pending_.push_back(ops.back());
        }
        return true;
    }

    // The last `n` pages of `from` go to the tail of `to` with the same handles: every unmap comes before the maps
    bool move(int from, int to, int n, std::vector<PageOp>& ops) {
        if (from == to || n < 0 || n > mapped(from) || mapped(to) + n > caps_[to]) return false;
        if (!open_) begin();
        std::vector<int> hs;
        for (int i = 0; i < n; ++i) {
            const int idx = mapped(from) - 1;
            hs.push_back(ranges_[from][idx]);
            ops.push_back({PageOp::Unmap, from, idx, hs.back()});
            ranges_[from].pop_back();
            pending_.push_back(ops.back());
        }
        for (const int h : hs) {
            ops.push_back({PageOp::Map, to, mapped(to), h});
            ranges_[to].push_back(h);
            pending_.push_back(ops.back());
        }
        return true;
    }

    void commit() {
        pending_.clear();
        open_ = false;
    }

    // `done` of the batch's calls were made: the calls that undo them (newest first) go to `undo`, and the books are
    // what they were before the batch
    void rollback(size_t done, std::vector<PageOp>& undo) {
        for (size_t i = std::min(done, pending_.size()); i-- > 0;) {
            PageOp u = pending_[i];
            u.kind = u.kind == PageOp::Map ? PageOp::Unmap : PageOp::Map;
            undo.push_back(u);
        }
        ranges_ = saved_ranges_;
        free_ = saved_free_;
        commit();
    }

private:
    void begin() {
        saved_ranges_ = ranges_;
        saved_free_ = free_;
        open_ = true;
    }

    int total_ = 0;
    bool open_ = false;
    std::vector<int> free_;                 // free handles; the next to take is at the back
    std::vector<std::vector<int>> ranges_;  // the handle of every mapped page of a range, in order
    std::vector<int> caps_;
    std::vector<PageOp> pending_;  // the calls of the open batch
    std::vector<std::vector<int>> saved_ranges_;
    std::vector<int> saved_free_;
};

}  // namespace tona::backend
