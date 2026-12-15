// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host unit tests for Metal GEMM shape policy and Inkling2 DSpark target_layers validation.
#pragma once

#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

#include "backends/metal/matmul_policy.h"
#include "backends/metal/models/inkling2/shape_check.h"

namespace test_metal_policy {

inline void check(bool cond, const char* expr, int line, int& fail) {
    if (!cond) {
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, line, expr);
        ++fail;
    }
}

template <typename Fn>
inline bool throws_runtime(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (const std::runtime_error&) {
        return true;
    }
}

inline void test_gemm_shape_policy(int& fail) {
    using tona::metal::metal_use_gemm_shape;
    using tona::metal::metal_use_grouped_experts_mv;

    // 8-aligned non-32-aligned F32/F16/BF16 shapes must fall back out of GEMM.
    check(!metal_use_gemm_shape(true, 0), "!metal_use_gemm_shape(true, 0)", __LINE__, fail);
    check(!metal_use_gemm_shape(true, 8), "!metal_use_gemm_shape(true, 8)", __LINE__, fail);
    check(!metal_use_gemm_shape(true, 16), "!metal_use_gemm_shape(true, 16)", __LINE__, fail);
    check(!metal_use_gemm_shape(true, 24), "!metal_use_gemm_shape(true, 24)", __LINE__, fail);
    check(!metal_use_gemm_shape(true, 40), "!metal_use_gemm_shape(true, 40)", __LINE__, fail);
    check(!metal_use_gemm_shape(true, 48), "!metal_use_gemm_shape(true, 48)", __LINE__, fail);
    check(!metal_use_gemm_shape(true, 56), "!metal_use_gemm_shape(true, 56)", __LINE__, fail);

    // 32-aligned positive K uses GEMM only when c.gemm is enabled.
    check(metal_use_gemm_shape(true, 32), "metal_use_gemm_shape(true, 32)", __LINE__, fail);
    check(metal_use_gemm_shape(true, 64), "metal_use_gemm_shape(true, 64)", __LINE__, fail);
    check(metal_use_gemm_shape(true, 96), "metal_use_gemm_shape(true, 96)", __LINE__, fail);
    check(metal_use_gemm_shape(true, 2048), "metal_use_gemm_shape(true, 2048)", __LINE__, fail);
    check(!metal_use_gemm_shape(false, 32), "!metal_use_gemm_shape(false, 32)", __LINE__, fail);
    check(!metal_use_gemm_shape(false, 64), "!metal_use_gemm_shape(false, 64)", __LINE__, fail);
    check(!metal_use_gemm_shape(false, 24), "!metal_use_gemm_shape(false, 24)", __LINE__, fail);

    // Expert GEMM fallback must dispatch ungrouped over sl.ids instead of reading gemm_split glist.
    check(!metal_use_grouped_experts_mv(false, false), "!metal_use_grouped_experts_mv(false, false)", __LINE__, fail);
    check(metal_use_grouped_experts_mv(false, true), "metal_use_grouped_experts_mv(false, true)", __LINE__, fail);
    check(!metal_use_grouped_experts_mv(true, false), "!metal_use_grouped_experts_mv(true, false)", __LINE__, fail);
    check(!metal_use_grouped_experts_mv(true, true), "!metal_use_grouped_experts_mv(true, true)", __LINE__, fail);
}

inline void test_dspark_target_layers(int& fail) {
    using tona::metal::ink::dspark_check_target_layers;

    // Valid taps: 0..n_visits-1 (visit outputs) and n_visits (post-output-norm state), all distinct.
    dspark_check_target_layers({2, 6, 12, 16}, 16);
    dspark_check_target_layers({0, 1, 2, 3}, 3);
    dspark_check_target_layers({16, 0, 8, 4}, 16);

    auto expect_bad = [&](const std::vector<int64_t>& taps, int64_t n_visits, const char* label) {
        check(throws_runtime([&] { dspark_check_target_layers(taps, n_visits); }), label, __LINE__, fail);
    };
    expect_bad({}, 16, "empty taps");
    expect_bad({0, 1, 2}, 16, "too few taps");
    expect_bad({0, 1, 2, 3, 4}, 16, "too many taps");
    expect_bad({0, 1, 2, 3}, 0, "zero visits");
    expect_bad({0, 1, 2, 3}, -1, "negative visits");
    expect_bad({-1, 2, 6, 16}, 16, "negative tap");
    expect_bad({std::numeric_limits<int64_t>::min(), 2, 6, 16}, 16, "int64_min tap");
    expect_bad({2, 6, 12, 17}, 16, "tap exceeds n_visits");
    expect_bad({2, 6, 12, std::numeric_limits<int64_t>::max()}, 16, "int64_max tap");
    expect_bad({2, 6, 6, 16}, 16, "duplicate tap");
    expect_bad({0, 16, 8, 0}, 16, "duplicate boundary tap");
}

inline void run_all(int& fail) {
    test_gemm_shape_policy(fail);
    test_dspark_target_layers(fail);
}

}  // namespace test_metal_policy
