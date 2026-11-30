// TONA_ROUTE_TRACE=file: one line per layer of a pass, "pass layer nb slots id:h|m ...", every routed expert of every
// token with its state in the layer cache when the plan starts (h resident, m miss). For the offline study of the
// expert cache (research/measurements/2026-11-30-cuda-expert-cache-4090.md); the pass counter rises when the layer
// index does not.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "backend/cuda/plan.h"

namespace tona::cuda {

inline void trace_route(uint32_t layer, int nb, int nu, const int* ids, const LruCache& cache) {
    static FILE* f =
        std::getenv("TONA_ROUTE_TRACE") != nullptr ? std::fopen(std::getenv("TONA_ROUTE_TRACE"), "w") : nullptr;
    if (f == nullptr) return;
    static int64_t pass = 0;
    static int64_t last = -1;
    if (static_cast<int64_t>(layer) <= last) ++pass;
    last = layer;
    std::fprintf(f, "%lld %u %d %d", static_cast<long long>(pass), layer, nb, cache.n_slots());
    for (int i = 0; i < nb * nu; ++i) std::fprintf(f, " %d:%c", ids[i], cache.lookup(ids[i]) >= 0 ? 'h' : 'm');
    std::fputc('\n', f);
    std::fflush(f);
}

}  // namespace tona::cuda
