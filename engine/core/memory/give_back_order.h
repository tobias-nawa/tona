// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Which pinned layers go back to the system first: the ones whose experts the routers pick least (the use counts of
// the profile summed per layer); without a profile the last layers go first. The layers that come back later are
// taken in the reverse order, the most used first.
#pragma once

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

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

}  // namespace tona::backend
