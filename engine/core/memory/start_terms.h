// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Terms of the engine's start that every model on the card shares, so that the setup counts them once for all.
#pragma once

#include <cstdint>

namespace tona::backend {

// CUDA: device memory the context takes before the engine plans (nvidia-smi shows the card before it): 136 MiB in
// three starts of 2026-12-24 on an RTX 5060 Ti, sm120, driver 580 (the idle start: 15,848 MiB free before and 15,711
// at the plan; the start beside a process holding 2 GiB: that process's own context was 2,184 - 2,048 = 136 MiB; the
// int8 start: 15,702), rounded up to 144 MiB. Other cards and drivers are not measured.
inline constexpr int64_t kCudaContextBytes = 144ll << 20;

// HIP: device memory that the runtime takes after the planner's first reading and before the cache is sized, which the
// engine does not see in its probe. Windows: the probe's empty kernel loads 13 MiB, and 111 MiB more are taken before
// the weights are in (the same 111 MiB with 7.1 GB and with 4.2 GB of weights, so no per-byte cost); measured
// 2026-12-23 on a Radeon Pro V710 (gfx1101), AMD HIP SDK. Linux: the probe's first launch loads everything (169 MiB,
// measured on an RX 9060 XT, gfx1200, ROCm 7), so nothing is left. Cause not proven: the gap was 8,101 and 8,089
// positions (110.7 and 110.6 MiB) with 7.09 and 4.18 GB of weights and 3.33 and 6.23 GB of pinned host memory, so it is
// not a per-byte cost, not pinned memory and not allocation rounding (the block counts differ); the memory all programs
// hold is logged after the probe, the weights and the buffers at every start ("VRAM: all programs hold ...") to settle
// it.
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

// HIP Inkling device arenas (backends/hip/runtime/inkling/device_arena.h): an arena takes the card in blocks of a
// 512th of its total and leaves the unused rest of its last block in no buffer. Three arenas exist (the weights, the
// buffers and caches, the drafter), so the engine's fit lowers the planned context by up to three blocks. Measured on
// an RX 9060 XT (block 31.8 MiB, bound 95.4 MiB): the unused ends logged 86.3 MiB in two starts with the drafter, and
// "the fit lowered the context" by 78 to 90 MiB in eight starts.
inline constexpr int64_t kHipArenaBlocksPerCard = 512;
inline constexpr int kHipArenaCount = 3;
constexpr int64_t hip_arena_block_bytes(int64_t card_bytes) { return card_bytes / kHipArenaBlocksPerCard; }
// What the setup takes off the plan for those unused ends. Windows counts the same bytes in kHipLateRuntimeBytes.
constexpr int64_t hip_plan_shortfall_bytes(int64_t card_bytes) {
#ifdef _WIN32
    (void)card_bytes;
    return 0;
#else
    return kHipArenaCount * hip_arena_block_bytes(card_bytes);
#endif
}

}  // namespace tona::backend
