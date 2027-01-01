// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Incremental chunked prefill state (PrefillSession) and continuous interleaving budget formulas (#3): lets Engine
// interleave bounded prefill chunks across concurrent arriving agents and active decoders without changing tokens.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "server/cache/run_split.h"
#include "server/generator.h"

namespace tona::server {

// Default target decode-stall ceiling (ms) when interleaving prefill with concurrent work and TONA_PREFILL_YIELD_MS
// was not explicitly set. Bounds inter-token latency while keeping kernel chunks efficient.
inline constexpr double kDefaultInterleaveBudgetMs = 250.0;
inline constexpr double kMinInterleaveBudgetMs = 100.0;

// Continuous slice budget (ms) for one prefill quantum under concurrent load.
// Scales smoothly as 1 / sqrt(concurrency) between the floor and base ceiling; SlicePlan never shrinks below 1 kernel
// chunk, so slow devices keep full chunk efficiency while fast GPUs bound decode stall.
inline double interleave_slice_budget_ms(double base_yield_ms, bool explicit_yield, size_t n_decoding,
                                         size_t n_prefilling) {
    const double safe_base = std::max(1.0, base_yield_ms);
    if (explicit_yield) {
        if (n_prefilling <= 1) return safe_base;
        const double scaled = safe_base / std::sqrt(static_cast<double>(n_prefilling));
        return std::clamp(scaled, std::min(50.0, safe_base), safe_base);
    }
    const double cap = std::min(safe_base, kDefaultInterleaveBudgetMs);
    const size_t total = std::max<size_t>(2, n_decoding + n_prefilling);
    const double scaled = cap / std::sqrt(static_cast<double>(total - 1));
    return std::clamp(scaled, std::min(kMinInterleaveBudgetMs, cap), cap);
}

// Fair decode window (ms) given to active decoders between interleaved prefill chunks.
inline double interleave_decode_window_ms(double slice_took_ms, double budget_ms, size_t n_decoding,
                                          size_t n_prefilling) {
    if (n_decoding == 0 || slice_took_ms <= 0.0) return 0.0;
    const double share = static_cast<double>(n_decoding) / static_cast<double>(std::max<size_t>(1, n_prefilling));
    return std::clamp(slice_took_ms * share, 0.0, std::max(slice_took_ms, std::max(0.0, budget_ms)));
}

// One contiguous stretch of a prompt (checkpoint segment, seam segment, or final stretch), preserving the exact
// split_run() boundaries of Generator::prefill() for bit-identical execution under TONA_DETERMINISTIC=1.
struct PrefillSegment {
    size_t from = 0;
    size_t to = 0;
    size_t prefill_total = 0;
    size_t prefill_done = 0;
    size_t forward_total = 0;
    bool final_seg = false;
    bool force_prefill = false;
    bool save_ckpt = false;
    bool ckpt_tail = false;
    bool ckpt_hint = false;
    bool save_seam = false;
    bool save_final = false;
};

// Incremental prefill state owned by Engine for one concurrently prefilling agent.
struct PrefillSession {
    std::vector<int32_t> prompt;
    std::vector<PrefillSegment> segs;
    std::vector<float> last_logits;
    SlicePlan plan{kPrefillYieldMs, 1, 0};
    PrefillInfo info;
    std::chrono::steady_clock::time_point t0;
    size_t seg_idx = 0;
    size_t tokens_computed_total = 0;
    size_t tokens_since_start = 0;
    int slot = -1;
    bool finished = false;

    bool done() const { return finished || seg_idx >= segs.size(); }
};

}  // namespace tona::server
