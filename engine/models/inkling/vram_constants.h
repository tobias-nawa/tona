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
// CUDA: the pass of a card that keeps every expert (ik_choose_pass: 12 % faster prefill at 17K than 2,048, 2 % slower
// at 58K)
inline constexpr int kCudaFullCardPass = 1024;
// Target layers whose features the DSpark drafter reads (the taps of IkDrafter::target_layers)
inline constexpr int kDsparkTargets = 4;
// CUDA: DSpark Q8_0 weights (about 504 MiB) plus scratch, without the draft KV
inline constexpr int64_t kCudaDrafterVramBytes = 640ll << 20;
// CUDA: the share of the link's bytes per second that decode reaches for experts in host RAM. Provisional: the 16 GB
// NVIDIA card (PCIe 4.0 x8, 15.75 GB/s per direction, index order, core layers filled first), 85 slots per layer: each
// draft position added to a pass costs 35 ms (widths 2, 4 and 7 on one line, 2026-12-23), which are the bytes of one
// token's missing picks per host_read_price.h (about 181 MB) in 35 ms, 5.17 GB/s. The two starts of the day imply 6.0
// and 8.2 GB/s with tokens per pass in the way. To be replaced by the mapped-read measurement of host_read.cu on that
// card
inline constexpr double kCudaHostReadLinkEfficiency = 5.17 / 15.754;
// The card of those starts: the setup counts a card of unknown bandwidth or link as this one
inline constexpr double kCudaReferenceDeviceGbs = 448.0;
inline constexpr int kCudaReferenceLinkGen = 4, kCudaReferenceLinkWidth = 8;
// HIP: device memory that the runtime takes after the planner's first reading and before the cache is sized, which the
// engine does not see in its probe. Windows: the probe's empty kernel loads 13 MiB, and 111 MiB more are taken before
// the weights are in (the same 111 MiB with 7.1 GB and with 4.2 GB of weights, so no per-byte cost); measured
// 2026-12-23 on a Radeon Pro V710 (gfx1101), AMD HIP SDK. Linux: the probe's first launch loads everything (169 MiB,
// measured on an RX 9060 XT, gfx1200, ROCm 7), so nothing is left.
#ifdef _WIN32
inline constexpr int64_t kHipLateRuntimeBytes = 111ll << 20;
#else
inline constexpr int64_t kHipLateRuntimeBytes = 0;
#endif
// HIP: the whole runtime figure the setup plans with before the engine ever ran (probe plus late part)
#ifdef _WIN32
inline constexpr int64_t kHipRuntimeBytes = (13ll << 20) + kHipLateRuntimeBytes;
#else
inline constexpr int64_t kHipRuntimeBytes = 169ll << 20;
#endif
// Host RAM left to the system when experts are mapped from the file
inline constexpr int64_t kHostHeadroomBytes = 1024ll << 20;

// Host bytes that experts may use: the free RAM less the headroom, at least 1
inline constexpr int64_t free_host_bytes_after_headroom(double host_ram_bytes) {
    return host_ram_bytes > static_cast<double>(kHostHeadroomBytes)
               ? static_cast<int64_t>(host_ram_bytes) - kHostHeadroomBytes
               : 1;
}

}  // namespace tona::inkling
