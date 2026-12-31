// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Helpers for kernels that use mma.sync.aligned.m16n8k16 (f16 inputs, f32 accumulators; needs sm_80 or higher, PTX ISA
// "Matrix multiply-accumulate operation using mma instruction") with the register layouts of the PTX ISA fragment
// tables for the .f16 shapes.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>

namespace tona::cuda::kern {

static __device__ __forceinline__ uint32_t wy_ld32(const __half* p) { return *reinterpret_cast<const uint32_t*>(p); }

static __device__ __forceinline__ uint32_t wy_pack(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    uint32_t u;
    memcpy(&u, &h, sizeof(u));
    return u;
}

static __device__ __forceinline__ void wy_mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ void wy_state_frags(const float (&s)[16][4], uint32_t (&f)[8][4]) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        f[i][0] = wy_pack(s[2 * i][0], s[2 * i][1]);
        f[i][1] = wy_pack(s[2 * i][2], s[2 * i][3]);
        f[i][2] = wy_pack(s[2 * i + 1][0], s[2 * i + 1][1]);
        f[i][3] = wy_pack(s[2 * i + 1][2], s[2 * i + 1][3]);
    }
}

}  // namespace tona::cuda::kern
