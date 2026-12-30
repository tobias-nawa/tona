// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The context the setup shows for Ministral 3 on a HIP card (core/setup/ministral_hip.cpp) against what the engine gave
// in a start on a 15.92 GiB card (backends/hip/models/ministral3/backend.hip fit_context): never above it, and at most
// 3 % below.
#include <cstdint>

#include "backends/hip/start_terms.h"
#include "core/flow.h"
#include "core/setup/kv_plan.h"
#include "core/setup/ministral_hip.h"
#include "testing/test_support.h"

namespace in = tona::install;
using namespace tona::test;

namespace {

constexpr int64_t kMiB = int64_t{1} << 20;
// the engine's start line: "14398 MiB free after the runtime, reserve 1024 MiB, weights 7490 MiB, work buffers 200
// MiB, 71680 B per position: 83145 positions fit", on a card of 15.92 GiB
constexpr int64_t kFreeAfterRuntimeMiB = 14398, kEngineFit = 83145;
constexpr double kCardGiB = 15.92;
constexpr double kLossShare = 0.03;
constexpr int64_t kLogValues = 4;  // free, reserve, weights and work buffers

void test_setup_never_above_the_engine() {
    in::Settings s;
    s.backend = "hip", s.model = "ministral-3-14b", s.drafter = "none";
    s.vram_total_gb = kCardGiB * 1.073741824, s.vram_used_gb = 0;
    s.vram_gb = s.vram_total_gb;
    const int64_t free_before_runtime = kFreeAfterRuntimeMiB * kMiB + tona::backend::kHipRuntimeBytes;
    const int64_t shown = in::ministral_hip_ctx(s, free_before_runtime, 262144);
    // the start line prints four byte counts in whole MiB: its own rounding is half a MiB each
    const int64_t rounding =
        kLogValues * kMiB / 2 / static_cast<int64_t>(in::kv_bytes_per_pos("hip", s.model, s.drafter));
    EXPECT(shown <= kEngineFit + rounding);
    EXPECT(static_cast<double>(shown) >= (1.0 - kLossShare) * static_cast<double>(kEngineFit));
    EXPECT(in::ministral_hip_ctx(s, free_before_runtime, 4096) == 4096);  // a small request is given whole
}

}  // namespace

int main() {
    return run("test_ministral_hip", [] { test_setup_never_above_the_engine(); });
}
