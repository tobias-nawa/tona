// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host-side lookahead candidate filtering and LRU victim selection for CUDA MoE expert prefetch.
// Has no CUDA runtime headers so it compiles and is unit-tested under ctest -L unit even with -DTONA_BACKEND_CUDA=OFF.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "backends/cuda/plan.h"

namespace tona::cuda {

struct PrefetchRequest {
    const int* cand = nullptr;  // [nb, stride] lookahead candidate expert IDs, best first per token
    int nb = 0;                 // number of tokens in the pass
    int stride = 0;             // candidate stride per token (Lookahead::kK)
    int rank_limit = 0;         // candidates per token considered for copy (pf_rank_)
    int max_copies = 0;         // maximum experts to copy ahead for this layer (pf_max_)
};

inline bool prefetch_request_valid(const PrefetchRequest& req) {
    return req.cand != nullptr && req.nb > 0 && req.stride > 0 && req.max_copies > 0;
}

// Marks all valid in-range lookahead candidates in `mask` so LruCache::pick_victim protects them from eviction.
// Out-of-range IDs (< 0 or >= min(n_expert, mask.size())) are ignored.
inline void mark_prefetch_mask(const PrefetchRequest& req, int n_expert, std::vector<uint8_t>& mask) {
    std::fill(mask.begin(), mask.end(), 0);
    if (!req.cand || req.nb <= 0 || req.stride <= 0 || n_expert <= 0) return;
    const int limit = std::min(n_expert, static_cast<int>(mask.size()));
    const size_t total = static_cast<size_t>(req.nb) * static_cast<size_t>(req.stride);
    for (size_t i = 0; i < total; ++i) {
        const int e = req.cand[i];
        if (e >= 0 && e < limit) mask[static_cast<size_t>(e)] = 1;
    }
}

// Selects up to `req.max_copies` non-resident, deduplicated, in-range experts for `cache` in rank-major order,
// invoking `copy_fn(expert, slot)` and installing each into `cache`. Stops early if the cache has no evictable slot;
// the caller still records its completion event whenever the return count > 0.
template <typename CopyFn>
inline int plan_prefetch_copies(const PrefetchRequest& req, LruCache& cache, std::vector<uint8_t>& mask,
                                std::vector<uint8_t>& seen, CopyFn&& copy_fn) {
    if (!prefetch_request_valid(req)) return 0;
    const int buf_limit = std::min(static_cast<int>(mask.size()), static_cast<int>(seen.size()));
    const int limit = std::min(cache.n_expert(), buf_limit);
    if (limit <= 0) return 0;
    mark_prefetch_mask(req, limit, mask);
    std::fill(seen.begin(), seen.end(), 0);
    const int rank_cap = std::clamp(req.rank_limit, 0, req.stride);
    int issued = 0;
    for (int r = 0; r < rank_cap && issued < req.max_copies; ++r) {
        for (int b = 0; b < req.nb && issued < req.max_copies; ++b) {
            const size_t idx = static_cast<size_t>(b) * static_cast<size_t>(req.stride) + static_cast<size_t>(r);
            const int e = req.cand[idx];
            if (e < 0 || e >= limit || seen[static_cast<size_t>(e)] || cache.lookup(e) >= 0) continue;
            seen[static_cast<size_t>(e)] = 1;
            const int slot = cache.pick_victim(mask);
            if (slot < 0) return issued;
            copy_fn(e, slot);
            cache.install(slot, e);
            ++issued;
        }
    }
    return issued;
}

}  // namespace tona::cuda
