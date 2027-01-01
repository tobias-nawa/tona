// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "server/cache/warm_up.h"

#include <chrono>
#include <cstdio>
#include <exception>
#include <vector>

namespace tona::server {

namespace {

// Warm-up runs on cold GPU clocks right after load; keep its timings out of the online pass-cost model (#89).
struct SuppressPassCost {
    Generator& gen;
    explicit SuppressPassCost(Generator& g) : gen(g) { gen.set_pass_cost_observing(false); }
    ~SuppressPassCost() { gen.set_pass_cost_observing(true); }
    SuppressPassCost(const SuppressPassCost&) = delete;
    SuppressPassCost& operator=(const SuppressPassCost&) = delete;
};

}  // namespace

double warm_up(Generator& gen, const Tokenizer& tok, bool backend_needs_warm_up) {
    if (!warm_up_enabled(backend_needs_warm_up) || gen.max_ctx() <= 32) return 0;
    const auto t0 = std::chrono::steady_clock::now();
    const SuppressPassCost suppress(gen);
    try {
        std::vector<int32_t> ids = tok.encode(warm_up_text(), /*parse_special=*/false);
        const int64_t cap = gen.max_ctx() - 16;
        if (static_cast<int64_t>(ids.size()) > cap) ids.resize(static_cast<size_t>(cap));
        gen.prefill(ids);
        gen.generate(8, [](int32_t) { return true; });
        gen.discard_running();  // not stashed, not a prefix of anything: the first request starts as on an unused
                                // server
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Warning: warm-up failed (%s), the first request pays the start\n", e.what());
        gen.recover();
        return 0;
    }
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace tona::server
