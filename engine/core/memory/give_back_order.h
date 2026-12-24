// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Which pinned layers go back to the system first: the ones whose experts the routers pick least (the use counts of
// the profile summed per layer). Without a profile no layer is known to be used less than another; the last layers go
// first only to make the choice fixed (all five shipped models have a profile). The layers that come back later are
// taken in the reverse order, the most used first.
#pragma once

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

#include "core/memory/priority.h"

namespace tona::backend {

inline std::vector<uint32_t> give_back_order(const std::vector<int64_t>& use, bool have_profile) {
    std::vector<uint32_t> order(use.size());
    std::iota(order.begin(), order.end(), 0u);
    if (have_profile)
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return use[a] < use[b]; });
    else
        std::reverse(order.begin(), order.end());
    return order;
}

// R of the RAM governor of the pinned tier: the RAM the user keeps for other programs (the reserve of the priority,
// scaled down on small machines as the stash reserve is), and at most what the start really left free. With all the
// free RAM of a 64 GB machine as R the tier would give experts back at 15 GB free although only the reserve is meant.
inline int64_t pin_governor_reserve(int64_t free_after_start, Priority p, double total_ram_gb) {
    const auto reserve = static_cast<int64_t>(effective_ram_reserve_gb(p, total_ram_gb) * 1e9);
    return std::min(free_after_start, reserve);
}

}  // namespace tona::backend
