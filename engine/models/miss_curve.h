// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// How the experts of a model miss a layer's slot cache: a property of the router and the prompts, replayed from one
// routing trace at every slot count (tools/cache_sim/curve.py) and checked against the engine's hit and miss counters;
// the card decides what a miss costs (core/memory/moe_price.h).
#pragma once

#include <array>
#include <cstddef>
#include <initializer_list>

namespace tona {

// Share of the distinct experts a layer needs in a pass that miss with `slots` experts of each layer on the card
struct MissPoint {
    int slots;
    double rate;
};

// Sorted by slots; no curve yet means every miss rate is unknown and the cache rule moves nothing. Fixed-capacity so
// measured curves in headers are constexpr and need no dynamic initialization.
struct MissCurve {
    static constexpr size_t kMaxPoints = 16;
    std::array<MissPoint, kMaxPoints> points{};
    size_t count = 0;

    constexpr MissCurve() = default;
    constexpr MissCurve(std::initializer_list<MissPoint> init) noexcept
        : count(init.size() < kMaxPoints ? init.size() : kMaxPoints) {
        size_t i = 0;
        for (const MissPoint& p : init) {
            if (i == count) break;
            points[i++] = p;
        }
    }
    constexpr bool empty() const noexcept { return count == 0; }
    constexpr size_t size() const noexcept { return count; }
    constexpr const MissPoint* begin() const noexcept { return points.data(); }
    constexpr const MissPoint* end() const noexcept { return points.data() + count; }
    constexpr const MissPoint& operator[](size_t i) const noexcept { return points[i]; }
};

}  // namespace tona
