// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// How the pages of the expert slots are shared by the layers (#1638). A layer of p pages holds floor(p * granule /
// record) slots, so the last page of a layer is part empty unless a whole number of records fills the pages. The layers
// need not hold the same number of slots: with the pages fixed, the total of slots is the pages' worth less what the
// layers leave empty, so the split puts the pages where a whole record ends (for a record of 1.7 MiB and pages of 2
// MiB, 17 pages hold exactly 20 records) and gives the leftover pages to the layers where one more page completes a
// record.
#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

namespace tona::backend {

struct PageSplit {
    std::vector<int> pages;  // per layer
    std::vector<int> slots;  // per layer
    int total_slots = 0;
};

namespace detail {

struct SplitShape {
    size_t record = 0, granule = 0;
    int pmin = 0;  // pages a layer needs for its minimum slots
    int slots_of(int p) const { return static_cast<int>(static_cast<size_t>(p) * granule / record); }
    // A move of k pages completes a record when k pages hold one more record than the layer gave up
    int max_move() const { return 1 + static_cast<int>((record + granule - 1) / granule); }
};

// One page count k that moves from layer i to layer j and gives a slot more; 0 when none does
inline int gainful_move(const SplitShape& sh, const std::vector<int>& pages, size_t i, size_t j) {
    for (int k = 1; k <= sh.max_move() && pages[i] - k >= sh.pmin; ++k)
        if (sh.slots_of(pages[i] - k) + sh.slots_of(pages[j] + k) > sh.slots_of(pages[i]) + sh.slots_of(pages[j]))
            return k;
    return 0;
}

// One pass over the layers: the first gainful move of each layer that gives pages is made
inline bool improve_once(const SplitShape& sh, std::vector<int>& pages) {
    bool moved = false;
    for (size_t i = 0; i < pages.size(); ++i) {
        if (i > 0 && pages[i] == pages[i - 1]) continue;  // layers with equal pages are tried once
        for (size_t j = 0; j < pages.size() && !moved; ++j) {
            const int k = i == j ? 0 : gainful_move(sh, pages, i, j);
            if (k == 0) continue;
            pages[i] -= k, pages[j] += k, moved = true;
        }
    }
    return moved;
}

}  // namespace detail

// `pages` pages of `granule` bytes for `layers` layers whose slots are `record` bytes; every layer keeps at least
// `min_slots` slots. Empty `pages` of the answer: the pages do not hold min_slots in every layer.
inline PageSplit split_pages(int pages, int layers, size_t record, size_t granule, int min_slots) {
    PageSplit s;
    if (layers <= 0 || record == 0 || granule == 0 || pages < 0) return s;
    detail::SplitShape sh{record, granule, 0};
    sh.pmin = static_cast<int>((static_cast<size_t>(std::max(0, min_slots)) * record + granule - 1) / granule);
    if (static_cast<long long>(sh.pmin) * layers > pages) return s;
    s.pages.assign(static_cast<size_t>(layers), sh.pmin);
    const int left = pages - sh.pmin * layers;
    for (int n = 0; n < left; ++n) ++s.pages[static_cast<size_t>(n % layers)];
    while (detail::improve_once(sh, s.pages)) {
    }
    for (const int p : s.pages) s.slots.push_back(sh.slots_of(p)), s.total_slots += s.slots.back();
    return s;
}

}  // namespace tona::backend
