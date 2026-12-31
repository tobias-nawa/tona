// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Shared sm_80+ tensor-core PTX helpers (ldmatrix, mma.sync.aligned.m16n8k16, cp.async) and host declaration for
// FlashAttention-2 HD = 256 prefill (kernels/tu/flash_attn_tc.cu).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>

namespace tona::cuda::kern {

struct AttnPrefillArgs;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ uint32_t tc_smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ int tc_swz(int row, int col_half) { return (row << 8) | (col_half ^ ((row & 7) << 3)); }

__device__ __forceinline__ uint32_t tc_pack_h2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    uint32_t u;
    memcpy(&u, &h, sizeof(u));
    return u;
}

__device__ __forceinline__ void tc_ldm_x4(uint32_t (&a)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(addr));
}

__device__ __forceinline__ void tc_ldm_x2(uint32_t (&b)[2], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(b[0]), "=r"(b[1]) : "r"(addr));
}

__device__ __forceinline__ void tc_ldm_x2_trans(uint32_t (&b)[2], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(b[0]), "=r"(b[1])
                 : "r"(addr));
}

__device__ __forceinline__ void tc_mma_m16n8k16(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void cp16(void* dst, const void* src, bool pred) {
    const uint32_t d = tc_smem_u32(dst);
    const int sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(sz));
}

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ void tc_apply_causal(float (&s)[4][4], int qpos0, int kv_base, int tid) {
    const int qpos1 = qpos0 + 8;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int c0 = kv_base + nt * 8 + tid * 2;
        if (c0 > qpos0) s[nt][0] = -INFINITY;
        if (c0 + 1 > qpos0) s[nt][1] = -INFINITY;
        if (c0 > qpos1) s[nt][2] = -INFINITY;
        if (c0 + 1 > qpos1) s[nt][3] = -INFINITY;
    }
}

#endif

void launch_gqa_prefill_tc_256(const AttnPrefillArgs& a, cudaStream_t st);

}  // namespace tona::cuda::kern
