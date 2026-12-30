// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The KV cache of a sequence on pages of the pool (kv_pages.h).
#include <algorithm>
#include <cstdio>

#include "backends/cuda/vmm/kv_pages.h"
#include "core/memory/page_take.h"

namespace tona::cuda {

KvRange KvPages::reserve(size_t max_bytes) {
    KvRange r;
    const size_t g = granule();
    const int pages = static_cast<int>((max_bytes + g - 1) / g);
    r.id = pages > 0 ? slots_.pages().add_range(pages) : -1;
    r.max_bytes = static_cast<size_t>(pages) * g;
    return r;
}

bool KvPages::ensure(std::vector<KvRange*>& ranges, const std::vector<size_t>& bytes) {
    if (slots_.pages().faulted()) {
        std::fprintf(stderr, "CUDA VMM KvPages: refusing ensure on faulted pool\n");
        return false;
    }
    const size_t g = granule();
    std::vector<int> add(ranges.size(), 0);
    int need = 0;
    for (size_t i = 0; i < ranges.size(); ++i) {
        const size_t want = std::min(ranges[i]->max_bytes, bytes[i]);
        const int pages = static_cast<int>((want + g - 1) / g) - slots_.pages().books_const().mapped(ranges[i]->id);
        add[i] = std::max(0, pages);
        need += add[i];
    }
    if (need == 0) return true;
    const tona::backend::TakePlan t = tona::backend::plan_take(need, slots_.pages().books_const().free_pages(),
                                                               slots_.pages_now(), slots_.least_now());
    if (!t.ok) return false;
    quiesce_();
    std::vector<tona::backend::PageOp> ops;
    tona::backend::PagePool& books = slots_.pages().books();
    for (size_t l = 0; l < t.give.size(); ++l)
        if (t.give[l] > 0) books.give(slots_.range_of(l), t.give[l], ops);
    for (size_t i = 0; i < ranges.size(); ++i)
        if (add[i] > 0) books.take(ranges[i]->id, add[i], ops);
    if (!slots_.pages().run(ops)) {
        std::fprintf(stderr, "CUDA VMM KvPages: ensure failed (%zu ops)%s\n", ops.size(),
                     slots_.pages().faulted() ? "; pool is faulted" : "");
        return false;
    }
    for (size_t i = 0; i < ranges.size(); ++i) ranges[i]->mapped = static_cast<size_t>(books.mapped(ranges[i]->id)) * g;
    for (size_t l = 0; l < t.give.size(); ++l)
        if (t.give[l] > 0) on_slots_(l, slots_.slots(l));
    return true;
}

void KvPages::shrink(std::vector<KvRange*>& ranges, const std::vector<size_t>& bytes) {
    if (slots_.pages().faulted()) {
        std::fprintf(stderr, "CUDA VMM KvPages: refusing shrink on faulted pool\n");
        return;
    }
    const size_t g = granule();
    tona::backend::PagePool& books = slots_.pages().books();
    std::vector<tona::backend::PageOp> ops;
    for (size_t i = 0; i < ranges.size(); ++i) {
        const int keep = static_cast<int>((bytes[i] + g - 1) / g);
        const int extra = books.mapped(ranges[i]->id) - keep;
        if (extra > 0) books.give(ranges[i]->id, extra, ops);
    }
    if (ops.empty()) return;
    quiesce_();
    if (!slots_.pages().run(ops)) {
        std::fprintf(stderr, "CUDA VMM KvPages: shrink failed (%zu ops)%s\n", ops.size(),
                     slots_.pages().faulted() ? "; pool is faulted" : "");
        return;
    }
    for (size_t i = 0; i < ranges.size(); ++i) ranges[i]->mapped = static_cast<size_t>(books.mapped(ranges[i]->id)) * g;
    regrow();
}

void KvPages::regrow() {
    if (slots_.pages().faulted()) {
        std::fprintf(stderr, "CUDA VMM KvPages: refusing regrow on faulted pool\n");
        return;
    }
    tona::backend::PagePool& books = slots_.pages().books();
    std::vector<tona::backend::PageOp> ops;
    std::vector<size_t> grown;
    for (size_t l = 0; l < static_cast<size_t>(slots_.layers()) && books.free_pages() > 0; ++l) {
        const int deficit = slots_.home_pages(l) - books.mapped(slots_.range_of(l));
        if (deficit > 0 && books.take(slots_.range_of(l), std::min(deficit, books.free_pages()), ops))
            grown.push_back(l);
    }
    if (ops.empty()) return;
    quiesce_();
    if (!slots_.pages().run(ops)) {
        std::fprintf(stderr, "CUDA VMM KvPages: regrow failed (%zu ops)%s\n", ops.size(),
                     slots_.pages().faulted() ? "; pool is faulted" : "");
        return;
    }
    for (const size_t l : grown) on_slots_(l, slots_.slots(l));
}

}  // namespace tona::cuda
