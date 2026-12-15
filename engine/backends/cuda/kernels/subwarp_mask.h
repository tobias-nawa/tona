// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host/device helper for exact CUDA subwarp active-lane masks (no CUDA runtime headers).
#pragma once

#include <cstdint>

namespace tona::cuda::kern {

#ifdef __CUDACC__
#define TONA_SUBWARP_HD __host__ __device__
#else
#define TONA_SUBWARP_HD
#endif

// Exact active-lane bitmask for an L-lane subwarp (L in {1, 2, 4, 8, 16, 32}) containing `lane` (0..31).
// Required on sm_70+ independent thread scheduling when sibling subwarps in the same 32-thread warp exit early.
TONA_SUBWARP_HD constexpr uint32_t subwarp_lane_mask(int L, int lane) {
    if (L >= 32) return 0xFFFFFFFFu;
    const uint32_t width = static_cast<uint32_t>(L);
    const uint32_t base = (static_cast<uint32_t>(lane) & 31u) & ~(width - 1u);
    return ((1u << width) - 1u) << base;
}

#undef TONA_SUBWARP_HD

}  // namespace tona::cuda::kern
