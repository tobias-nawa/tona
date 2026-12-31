// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Router picks counted per (layer, expert) on the device while TONA_EXPERT_PROFILE_OUT is set; written at exit in the
// expert profile format (core/experts/expert_profile.h) that the Mega path reads.
#pragma once

#include <cstdint>

namespace tona::gpu::inkling {

class PickCounts {
public:
    PickCounts() = default;
    PickCounts(const PickCounts&) = delete;
    PickCounts& operator=(const PickCounts&) = delete;
    ~PickCounts();

    // Allocates the counters when TONA_EXPERT_PROFILE_OUT names a file; otherwise stays off
    void init(int layers, int experts);
    // Counter row of a layer, or nullptr when off
    uint32_t* row(int layer) const {
        return dev_ && layer >= 0 && layer < layers_ ? dev_ + (int64_t)layer * experts_ : nullptr;
    }
    // Adds the counts to the file's (when present) and writes it; called once at exit
    void write() noexcept;

private:
    uint32_t* dev_ = nullptr;
    int layers_ = 0, experts_ = 0;
};

}  // namespace tona::gpu::inkling
