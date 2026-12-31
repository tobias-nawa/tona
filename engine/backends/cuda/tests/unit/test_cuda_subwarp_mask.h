// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#pragma once
// Unit tests for exact CUDA subwarp active-lane masks (kernels/subwarp_mask.h).
#include <bit>
#include <cstdint>

#include "backends/cuda/kernels/subwarp_mask.h"
#include "testing/test_support.h"

namespace tona::cuda::test_subwarp_mask {

using kern::subwarp_lane_mask;

static_assert(subwarp_lane_mask(32, 0) == 0xFFFFFFFFu);
static_assert(subwarp_lane_mask(32, 31) == 0xFFFFFFFFu);
static_assert(subwarp_lane_mask(16, 0) == 0x0000FFFFu);
static_assert(subwarp_lane_mask(16, 15) == 0x0000FFFFu);
static_assert(subwarp_lane_mask(16, 16) == 0xFFFF0000u);
static_assert(subwarp_lane_mask(16, 31) == 0xFFFF0000u);
static_assert(subwarp_lane_mask(8, 0) == 0x000000FFu);
static_assert(subwarp_lane_mask(8, 7) == 0x000000FFu);
static_assert(subwarp_lane_mask(8, 8) == 0x0000FF00u);
static_assert(subwarp_lane_mask(8, 16) == 0x00FF0000u);
static_assert(subwarp_lane_mask(8, 24) == 0xFF000000u);
static_assert(subwarp_lane_mask(4, 3) == 0x0000000Fu);
static_assert(subwarp_lane_mask(4, 28) == 0xF0000000u);
static_assert(subwarp_lane_mask(2, 30) == 0xC0000000u);
static_assert(subwarp_lane_mask(1, 0) == 0x00000001u);
static_assert(subwarp_lane_mask(1, 31) == 0x80000000u);

inline void verify_width(int width) {
    const int groups = 32 / width;
    uint32_t covered = 0;
    for (int g = 0; g < groups; ++g) {
        const uint32_t expected = (width == 32) ? 0xFFFFFFFFu : (((1u << width) - 1u) << (g * width));
        EXPECT((covered & expected) == 0u);
        covered |= expected;
        for (int j = 0; j < width; ++j) {
            const int lane = g * width + j;
            const uint32_t mask = subwarp_lane_mask(width, lane);
            EXPECT(mask == expected);
            EXPECT(std::popcount(mask) == width);
            EXPECT((mask & (1u << lane)) != 0u);
            for (int off = width / 2; off > 0; off >>= 1) {
                const int peer = lane ^ off;
                EXPECT((mask & (1u << peer)) != 0u);
                EXPECT(subwarp_lane_mask(width, peer) == mask);
            }
        }
    }
    EXPECT(covered == 0xFFFFFFFFu);
}

inline void verify_partial_warp_isolation(int width, int active_groups) {
    uint32_t exited_lanes = 0;
    for (int lane = active_groups * width; lane < 32; ++lane) exited_lanes |= (1u << lane);
    for (int lane = 0; lane < active_groups * width; ++lane) {
        const uint32_t mask = subwarp_lane_mask(width, lane);
        EXPECT((mask & exited_lanes) == 0u);
    }
}

inline void run_all() {
    for (int width : {1, 2, 4, 8, 16, 32}) verify_width(width);
    verify_partial_warp_isolation(8, 1);
    verify_partial_warp_isolation(8, 2);
    verify_partial_warp_isolation(8, 3);
    verify_partial_warp_isolation(16, 1);
}

}  // namespace tona::cuda::test_subwarp_mask
