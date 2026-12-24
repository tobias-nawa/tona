// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <hip/hip_runtime.h>

#include <cstdio>
#include <exception>
#include <vector>

#include "backends/hip/runtime/inkling/pick_counts.h"
#include "base/env.h"
#include "core/experts/expert_profile.h"

namespace tona::gpu::inkling {

void PickCounts::init(int layers, int experts) {
    if (!env::text("TONA_EXPERT_PROFILE_OUT")) return;
    layers_ = layers, experts_ = experts;
    const size_t n = (size_t)layers * (size_t)experts;
    if (hipMalloc(&dev_, n * sizeof(uint32_t)) != hipSuccess) {
        dev_ = nullptr;
        return;
    }
    (void)hipMemset(dev_, 0, n * sizeof(uint32_t));
}

void PickCounts::write() noexcept {
    if (!dev_) return;
    try {
        const char* out = env::text("TONA_EXPERT_PROFILE_OUT");
        const auto layout = backend::ExpertLayout::uniform((uint32_t)layers_, (uint32_t)experts_);
        std::vector<uint32_t> sum((size_t)layers_ * (size_t)experts_);
        (void)hipDeviceSynchronize();
        (void)hipMemcpy(sum.data(), dev_, sum.size() * sizeof(uint32_t), hipMemcpyDeviceToHost);
        std::vector<uint32_t> before = backend::read_expert_profile(out, layout, "gpu::inkling");
        for (size_t i = 0; i < before.size() && i < sum.size(); i++) sum[i] += before[i];
        if (!backend::write_expert_profile(out, layout, sum)) std::fprintf(stderr, "cannot write %s\n", out);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "expert profile not written: %s\n", e.what());
    }
}

PickCounts::~PickCounts() {
    write();
    if (dev_) (void)hipFree(dev_);
}

}  // namespace tona::gpu::inkling
