// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Buffer sizes and headroom of the Inkling backends that the setup's context plan has to count the same way: one
// definition for the engine and for the installer (see vram_geometry.h for the formulas that use them).
#pragma once

#include <cstdint>

namespace tona::inkling {

// HIP: tokens of one prompt chunk (backends/hip/runtime/inkling/forward.h Forward::kChunk)
inline constexpr int kHipPromptChunk = 1024;
// CUDA: default tokens of one forward pass, the pass the plan starts from (ik_forward.h kIkMaxPass). The engine takes
// 1024 or 2048 where the context it wants still fits (ik_choose_pass); the setup plans the default.
inline constexpr int kCudaDefaultPass = 512;
// Target layers whose features the DSpark drafter reads (the taps of IkDrafter::target_layers)
inline constexpr int kDsparkTargets = 4;
// CUDA: DSpark Q8_0 weights (about 504 MiB) plus scratch, without the draft KV
inline constexpr int64_t kCudaDrafterVramBytes = 640ll << 20;
// Host RAM left to the system when experts are mapped from the file
inline constexpr int64_t kHostHeadroomBytes = 1024ll << 20;

// Host bytes that experts may use: the free RAM less the headroom, at least 1
inline constexpr int64_t free_host_bytes_after_headroom(double host_ram_bytes) {
    return host_ram_bytes > static_cast<double>(kHostHeadroomBytes)
               ? static_cast<int64_t>(host_ram_bytes) - kHostHeadroomBytes
               : 1;
}

}  // namespace tona::inkling
