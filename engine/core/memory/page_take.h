// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Where the pages for a growing cache come from (#1638): the free pages first, then the expert slots of the last
// layers, the last layer first, each down to its least pages (the slots a pass needs). The host plan (grow_plan.h) and
// the start take the pages in this order, so the numbers of the setup are the ones the engine reaches. Pure; the caller
// turns the answer into page moves (page_pool.h) and shrinks the LruCache of each layer by the slots its lost pages
// held.
#pragma once

#include <algorithm>
#include <vector>

namespace tona::backend {

struct TakePlan {
    bool ok = false;
    int from_free = 0;
    std::vector<int> give;  // pages each layer gives (0 for the ones that keep theirs)
};

// `need` pages; `free_pages` in the pool; `pages[l]` and `least[l]` per slot layer, in layer order
inline TakePlan plan_take(int need, int free_pages, const std::vector<int>& pages, const std::vector<int>& least) {
    TakePlan t;
    t.give.assign(pages.size(), 0);
    if (need < 0) return t;
    t.from_free = std::min(need, std::max(0, free_pages));
    int left = need - t.from_free;
    for (size_t i = pages.size(); i-- > 0 && left > 0;) {
        const int spare = std::max(0, pages[i] - (i < least.size() ? least[i] : 0));
        t.give[i] = std::min(left, spare);
        left -= t.give[i];
    }
    t.ok = left == 0;
    return t;
}

}  // namespace tona::backend
