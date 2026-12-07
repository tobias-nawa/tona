// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Internal per-requirement scoring, desktop contention, and statistical top-band comparison helpers
// shared by `recommend.cpp` and `rank.cpp`.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "core/setup/recommend.h"

namespace tona::install::setup_detail {

// Physical memory reserves and statistical equivalence constants for model ranking.
inline constexpr double kDesktopVramReserveGb =
    1.5;                                             // GB reserved for desktop compositor and KV cache on discrete GPUs
inline constexpr double kUnifiedKvOverheadGb = 1.5;  // GB runtime and KV headroom on unified memory
inline constexpr double kUnifiedGpuFraction = 0.78;  // macOS wired GPU pool fraction, matching budget_for_class
inline constexpr double kComfortContentionMax = 0.40;  // interference-free floor when spill == 0 (<= 40% unified RAM)
inline constexpr double kStatTiePct = 3.0;             // statistical equivalence band: ~1 SE at n=110 items around 90%
inline constexpr double kContentionTieEps = 0.02;      // contention gap treated as equal (~0.4 GB on 32-64 GB machines)

struct ReqScore {
    bool is_strong = false;
    bool is_weak = false;
    bool has_weak = false;  // any selected requirement explicitly weak (used for multi-requirement aggregation)
    bool measured = false;
    double pct = -1.0;  // 0..100 when parsed, -1 when unmeasured
    int passed = -1;
    int total = 0;
    double fallback_pct = -1.0;
    int overall_strong = 0;
    int fit_rank = 3;         // 0=Vram, 1=Ram, 2=Tight, 3=TooLarge
    double contention = 0.0;  // continuous desktop interference (0.0 = interference-free)
    double decode_tps = 0.0;
    uint64_t size_bytes = 0;
};

// Fixed reference anchor computed before sorting or winner selection so comparisons stay strictly transitive.
struct BandAnchor {
    int best_tier = -1;
    double best_pct = -1.0;
    double min_contention = 1e9;
};

std::string upper_ascii(std::string_view s);
double card_decode_tps(const offer::ModelCard& c);
ReqScore coding_score(const offer::ModelCard& c, const std::string& lang_id, const HwBudget& budget);
ReqScore knowledge_score(const offer::ModelCard& c, const std::string& lang_id, const HwBudget& budget);

int quality_tier(const ReqScore& s);
double effective_pct(const ReqScore& s);
bool in_top_band(const ReqScore& s, const BandAnchor& anchor);
BandAnchor compute_band_anchor(const std::vector<ReqScore>& scores);
bool compare_band_score(const ReqScore& a, const ReqScore& b, const BandAnchor& anchor);

}  // namespace tona::install::setup_detail
