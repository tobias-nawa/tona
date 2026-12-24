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
// CUDA: the DSpark drafter's tensors in the file (the installer's InklingFiles::drafter_weights is the same number, a
// test holds them equal)
inline constexpr int64_t kCudaDrafterWeightBytes = 491956352;
// CUDA: what the drafter takes beyond its tensors, without the draft feature buffer (that one is in the work buffers):
// its rings and scratch (about 8 MiB beside the 12 MiB of rings the engine reports) and the driver's rounding and
// kernel modules of the drafter's first launches, 57 to 63 MiB in the stage log of the 16 GB card at passes of 512 and
// 1,024 (568 and 544 MiB taken, less the tensors and the 36 and 18 MiB of feature buffer), taken at the larger one
inline constexpr int64_t kCudaDrafterExtraBytes = 63ll << 20;
// CUDA: the drafter's copy of its rings that a snapshot keeps (338 against 323 MiB planned at a pass of 1,024, 258
// against 243 at 512: the same 12 MiB)
inline constexpr int64_t kCudaDrafterSaveBytes = 12ll << 20;
// CUDA: the split-K partial buffer of the row GEMM, four buffers of kIkRowPartFloats (1 << 20) floats
// (backends/cuda/kernels/ik_rowgemm.h)
inline constexpr int64_t kCudaRowPartBytes = 4ll * (1ll << 20) * 4;
// CUDA: the granule of cudaMalloc: a buffer of 2 MiB or more takes its size rounded up to it, smaller ones are packed
// by the driver (stage log of the 16 GB card: the rounding bound of the 523 buffers under 1 MiB, 966 MiB, did not
// occur; the 151 buffers of 2 MiB and more cost 138 MiB, the plan 10,449 plus 138 against 10,548 taken)
inline constexpr int64_t kCudaGranuleBytes = 2ll << 20;
// CUDA: the graphs of the narrow passes: decode without logits and the verify widths 1 to 8 with them (warm_graphs
// captures nine), each holding device memory for the kernel parameters of every node, in proportion to the layer visits
// of a token: 200 MiB of nine graphs over 48 visits at the 16 GB card (188 MiB at 83 expert slots), 0.463 MiB a visit
inline constexpr int kCudaGraphCount = 9;
inline constexpr int64_t kCudaGraphBytesPerVisit = 475ll << 10;
// CUDA: the share of the link's bytes per second that a kernel reaches when it reads mapped host memory with four or
// more blocks: 9.6 to 10.2 GB/s on the 16 GB NVIDIA card (PCIe 4.0 x8, 15.75 GB/s per direction), cudaMemcpyAsync 8.4
// (bench of 2026-12-23). The engine measures it (backends/cuda/host_read.cu); the setup, which has no card to measure,
// takes the link the card reports times this share. What a decode pass reaches of that rate is
// kDecodeBandwidthShare (host_read_price.h), the same share as for its own memory
inline constexpr double kCudaMappedReadLinkShare = 10.0 / 15.754;
// The card of those starts: the setup counts a card of unknown bandwidth or link as this one
// The host-to-device copy that fills the ring of the host experts reaches 8.4 GB/s of the 15.75 GB/s of a PCIe 4.0 x8
// link (RTX 5060 Ti, 2026-12-23, timed pinned copy of an expert block); the setup uses this share of the link it
// reports
inline constexpr double kCudaCopyLinkShare = 8.4 / 15.754;
inline constexpr double kCudaReferenceDeviceGbs = 448.0;
inline constexpr int kCudaReferenceLinkGen = 4, kCudaReferenceLinkWidth = 8;
// HIP: the card of the decode measurements (RX 9060 XT: 315 GB/s, PCIe 5.0 x16), for a card of unknown bandwidth or
// link. A pinned copy to the card reads 55.7 of the link's 63.0 GB/s (0.884, 2026-12-23); the pass reaches all of that.
inline constexpr double kHipReferenceDeviceGbs = 315.0;
inline constexpr int kHipReferenceLinkGen = 5, kHipReferenceLinkWidth = 16;
inline constexpr double kHipCopyLinkShare = 55.7 / 63.015;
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
// CUDA: device memory the context takes before the engine plans (nvidia-smi shows the card before it): 136 MiB in
// three starts of 2026-12-24 on an RTX 5060 Ti, sm120, driver 580 (the idle start: 15,848 MiB free before and 15,711
// at the plan; the start beside a process holding 2 GiB: that process's own context was 2,184 - 2,048 = 136 MiB; the
// int8 start: 15,702), rounded up to 144 MiB. Other cards and drivers are not measured.
inline constexpr int64_t kCudaContextBytes = 144ll << 20;
// CUDA Inkling: bytes of cache that the engine's start gives up against its own plan, so that what the setup shows is
// not above what the engine gives. Planned against given positions, in MiB at 22,528 B per position: 26.4 idle, 24.0
// int8 start, 18.8 with 2 GiB held (the work buffers are 450 against 448 MiB planned, 2 of them). The rest has no cause
// yet, it does not scale with positions or with the experts on the card, so it is one amount: the largest of the
// three, rounded up to 32 MiB. It comes off the positions of the plan, not off the card, because a plan held back by
// the loss cap does not change with the card's bytes.
// TODO(#1636): find the allocation that the plan does not count and replace this term.
inline constexpr int64_t kCudaPlanShortfallBytes = 32ll << 20;
// HIP Linux: device bytes that the engine's fit takes off the plan (the setup counts them as runtime memory), and that
// the setup's own plan lies above the engine's by. Six Inkling starts on an RX 9060 XT (ROCm 7, 2026-12-23 and 24):
// "the fit lowered the context" by 78, 78, 78, 85, 85 and 84 MiB, and the setup's plan was 12 MiB above the engine's
// plan in the start with the card as the setup saw it: 97 MiB, rounded up to 104. Windows counts the same bytes in
// kHipLateRuntimeBytes, so the term is 0 there. The cause is open (see kHipLateRuntimeBytes).
// TODO(#1636): find the allocation that the plan does not count and replace this term.
#ifdef _WIN32
inline constexpr int64_t kHipPlanShortfallBytes = 0;
#else
inline constexpr int64_t kHipPlanShortfallBytes = 104ll << 20;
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
