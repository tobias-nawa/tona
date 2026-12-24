// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// A loan of device memory out of the pool (Backend::lend_scratch: the page reader, the image encoder): one contiguous
// range of `pages` pages, made of the free pages first and then of pages of the donors, the last layers' slot ranges.
// A donor may give all its pages down to `keep` (a loan evicts whole layers today). The loan and its return are one
// batch each, run between two passes; the caller shrinks the cache of every donor by the slots its lost pages held and
// grows it by the same on the return. Pure books on top of core/memory/page_pool.h.
#pragma once

#include <algorithm>
#include <utility>
#include <vector>

#include "core/memory/page_pool.h"

namespace tona::backend {

struct Loan {
    int range = -1;                           // the loan's range
    int from_free = 0;                        // pages that came from the free list
    std::vector<std::pair<int, int>> donors;  // (range, pages) taken from each donor, in the order taken
    int pages() const {
        int n = from_free;
        for (const auto& d : donors) n += d.second;
        return n;
    }
};

struct LendAsk {
    int range = -1;           // the loan's range
    int pages = 0;            // how many
    std::vector<int> donors;  // ranges in the order they give first (the last layer first)
    std::vector<int> keep;    // pages donor i keeps
};

// `donors` are ranges in the order they give first (the last layer first); `keep[i]` is the pages donor i keeps.
// False (the books unchanged) when the free pages and the donors cannot make `pages`, or the loan range is too small.
inline bool lend(PagePool& p, const LendAsk& ask, std::vector<PageOp>& ops, Loan& out) {
    const int range = ask.range, pages = ask.pages;
    const std::vector<int>& donors = ask.donors;
    const std::vector<int>& keep = ask.keep;
    if (pages < 0 || p.mapped(range) + pages > p.capacity(range)) return false;
    Loan loan;
    loan.range = range;
    loan.from_free = std::min(pages, p.free_pages());
    int need = pages - loan.from_free;
    for (size_t i = 0; i < donors.size() && need > 0; ++i) {
        const int give = std::min(need, std::max(0, p.mapped(donors[i]) - (i < keep.size() ? keep[i] : 0)));
        if (give > 0) loan.donors.emplace_back(donors[i], give);
        need -= give;
    }
    if (need > 0) return false;
    std::vector<PageOp> made;
    for (const auto& d : loan.donors) p.give(d.first, d.second, made);
    p.take(range, pages, made);
    p.commit();
    ops.insert(ops.end(), made.begin(), made.end());
    out = std::move(loan);
    return true;
}

// The loan goes back: the donors get their pages again, the rest returns to the free list
inline bool unlend(PagePool& p, const Loan& loan, std::vector<PageOp>& ops) {
    if (loan.range < 0 || p.mapped(loan.range) < loan.pages()) return false;
    for (const auto& d : loan.donors)
        if (p.mapped(d.first) + d.second > p.capacity(d.first)) return false;
    std::vector<PageOp> made;
    p.give(loan.range, loan.pages(), made);
    for (auto it = loan.donors.rbegin(); it != loan.donors.rend(); ++it) p.take(it->first, it->second, made);
    p.commit();
    ops.insert(ops.end(), made.begin(), made.end());
    return true;
}

}  // namespace tona::backend
