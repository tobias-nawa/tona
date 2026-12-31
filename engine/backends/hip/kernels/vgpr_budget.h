// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Registers a thread may use so that the workgroups meant to share a compute unit fit into its SIMDs. Above the cap the
// compiler's occupancy drops one wave per SIMD and the second workgroup no longer starts: a Q4_K gate/up tile with 195
// registers instead of 192 lost half of its gain.
//
// The numbers are those of the wave32 GPUs (RDNA3, gfx11, and RDNA4, gfx12): 1536 registers per lane in each SIMD, two
// SIMDs per compute unit, 64 KB of LDS per compute unit (128 KB per workgroup processor of two). Check: the compiler's
// occupancy table (-Rpass-analysis=kernel-resource-usage) gives 8 waves per SIMD up to 192 registers and 7 from 195 to
// 219 for gfx1100, gfx1151 and gfx1200 alike, which is 1536 / waves. Source: AMD RDNA3 and RDNA4 ISA guides, "vector
// registers" and "LDS" (the workgroup processor sections); a GPU with other sizes gets its own constants here.
#pragma once

#include <cstddef>

namespace tona::gpu {

constexpr int SIMD_VGPRS = 1536;
constexpr int SIMDS_PER_CU = 2;
constexpr size_t LDS_BYTES_PER_CU = 64 * 1024;
constexpr int VGPR_GRANULE = 8;  // registers are allocated in blocks of this many (wave32)
constexpr int WAVE_SIZE = 32;

// Workgroups of lds_bytes that the LDS of one compute unit holds (at least one)
constexpr int workgroups_per_cu(size_t lds_bytes) {
    return lds_bytes == 0 || lds_bytes > LDS_BYTES_PER_CU ? 1 : static_cast<int>(LDS_BYTES_PER_CU / lds_bytes);
}

// Waves in each SIMD when workgroups_per_cu(lds_bytes) workgroups of `threads` threads share a compute unit: the value
// for amdgpu_waves_per_eu, which makes the compiler stay within vgpr_cap
constexpr int waves_per_simd(int threads, size_t lds_bytes) {
    const int waves = workgroups_per_cu(lds_bytes) * (threads / WAVE_SIZE);
    return (waves + SIMDS_PER_CU - 1) / SIMDS_PER_CU;
}

// Registers per thread at which those waves fit into the register file of a SIMD
constexpr int vgpr_cap(int threads, size_t lds_bytes) {
    return SIMD_VGPRS / waves_per_simd(threads, lds_bytes) / VGPR_GRANULE * VGPR_GRANULE;
}

static_assert(vgpr_cap(256, 32 * 1024) == 192, "two workgroups of 8 waves: 8 waves per SIMD, 1536 / 8");

}  // namespace tona::gpu
