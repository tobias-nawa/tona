// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The device memory a backend without expert slots lends to the page reader (Backend::lend_scratch): one block that
// holds the chat's state. While the block is lent, the state is copied to host RAM; when it comes back, it is copied
// to the same addresses, so pointers and captured graphs stay valid. The block is a list of pieces, each with the rule
// by which it is saved. A piece cannot be added without a rule, and seal() refuses a block that has bytes no piece
// owns, so a buffer carved from the block and left out of the list stops the start instead of losing state silently.
// Backend-free: the backends copy the runs this class names.
#pragma once

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tona::backend {

enum class StateRule {
    Whole,       // every byte is state: saved and restored whole (rings, convolution state, summaries)
    RowsPrefix,  // sections of section_bytes, in each the live rows of row_bytes (the cache of a layer or plane)
    Scratch,     // rewritten before it is read, or padding: not saved
};

struct StatePiece {
    std::string name;
    size_t offset = 0;
    size_t bytes = 0;
    StateRule rule = StateRule::Whole;
    size_t section_bytes = 0;  // RowsPrefix: bytes of one section (a layer's cache rows at the capacity of the block)
    size_t row_bytes = 0;      // RowsPrefix: bytes of one position in a section
};

// Rows [row0, row0 + rows) of every section that a chat has written (a chat of a shared cache owns a region of rows)
struct RowSpan {
    size_t row0 = 0;
    size_t rows = 0;
};

class StateBlock {
public:
    struct Run {
        size_t offset = 0;
        size_t bytes = 0;
    };

    explicit StateBlock(size_t bytes) : bytes_(bytes) {}

    // Throws std::logic_error for a piece that does not fit its own rule or the block
    void add(StatePiece p) {
        if (p.name.empty()) fail("a piece without a name");
        if (p.bytes == 0) fail(p.name + ": no bytes");
        if (p.offset > bytes_ || p.bytes > bytes_ - p.offset) fail(p.name + ": outside the block");
        if (p.rule == StateRule::RowsPrefix && (p.row_bytes == 0 || p.section_bytes < p.row_bytes ||
                                                p.section_bytes % p.row_bytes != 0 || p.bytes % p.section_bytes != 0))
            fail(p.name + ": sections and rows do not divide the piece");
        pieces_.push_back(std::move(p));
        sealed_ = false;
    }

    // Every byte of the block belongs to exactly one piece (padding is a Scratch piece of its own)
    void seal() {
        std::vector<const StatePiece*> by_offset;
        by_offset.reserve(pieces_.size());
        for (const StatePiece& p : pieces_) by_offset.push_back(&p);
        std::sort(by_offset.begin(), by_offset.end(),
                  [](const StatePiece* a, const StatePiece* b) { return a->offset < b->offset; });
        size_t at = 0;
        for (const StatePiece* p : by_offset) {
            if (p->offset < at) fail(p->name + ": overlaps the piece before it");
            if (p->offset > at)
                fail("bytes " + std::to_string(at) + ".." + std::to_string(p->offset) + " belong to no piece (before " +
                     p->name + ")");
            at = p->offset + p->bytes;
        }
        if (at != bytes_) fail("bytes " + std::to_string(at) + ".." + std::to_string(bytes_) + " belong to no piece");
        sealed_ = true;
    }

    size_t bytes() const { return bytes_; }
    const std::vector<StatePiece>& pieces() const { return pieces_; }

    // What to save when the rows below `pos` are live (one chat from row 0); needs seal()
    std::vector<Run> runs(size_t pos) const { return runs(std::vector<RowSpan>{{0, pos}}); }

    // What to save for the given live rows of the sections, in the order of the pieces and spans; needs seal(). A span
    // is cut at the end of the section.
    std::vector<Run> runs(const std::vector<RowSpan>& live) const {
        if (!sealed_) fail("the block is not sealed");
        std::vector<Run> r;
        for (const StatePiece& p : pieces_) {
            if (p.rule == StateRule::Scratch) continue;
            if (p.rule == StateRule::Whole) {
                r.push_back({p.offset, p.bytes});
                continue;
            }
            const size_t rows = p.section_bytes / p.row_bytes;
            for (size_t s = 0; s < p.bytes / p.section_bytes; ++s) {
                for (const RowSpan& sp : live) {
                    const size_t from = std::min(sp.row0, rows);
                    const size_t to = sp.rows >= rows - from ? rows : from + sp.rows;
                    if (to > from)
                        r.push_back({p.offset + s * p.section_bytes + from * p.row_bytes, (to - from) * p.row_bytes});
                }
            }
        }
        return r;
    }

    size_t saved_bytes(size_t pos) const { return saved_bytes(std::vector<RowSpan>{{0, pos}}); }
    size_t saved_bytes(const std::vector<RowSpan>& live) const {
        size_t n = 0;
        for (const Run& r : runs(live)) n += r.bytes;
        return n;
    }

private:
    [[noreturn]] static void fail(const std::string& what) { throw std::logic_error("state block: " + what); }

    size_t bytes_;
    std::vector<StatePiece> pieces_;
    bool sealed_ = false;
};

}  // namespace tona::backend
