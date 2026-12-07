// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#pragma once
#include <hip/hip_runtime.h>

namespace tona::gpu {

using wmma_half8 = _Float16 __attribute__((ext_vector_type(8)));
using wmma_half16 = _Float16 __attribute__((ext_vector_type(16)));
using wmma_float8 = float __attribute__((ext_vector_type(8)));

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__)
#define TONA_HIP_RDNA3 1

__device__ __forceinline__ int wmma_xor16_i32(int v) {
    return __builtin_amdgcn_permlanex16(0, v, 0x76543210u, 0xfedcba98u, false, false);
}
__device__ __forceinline__ float wmma_xor16_f32(float v) {
    return __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210u, 0xfedcba98u, false, false));
}

__device__ __forceinline__ int wmma_row(int kh, int e) { return e * 2 + (kh >> 3); }

__device__ __forceinline__ wmma_half16 wmma_half8_to_16(wmma_half8 v) {
    const int h = (threadIdx.x & 31) >> 4;
    int s[4], r[4], out[8];
    __builtin_memcpy(s, &v, 16);
#pragma unroll
    for (int i = 0; i < 4; i++) r[i] = wmma_xor16_i32(s[i]);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        out[i] = h ? r[i] : s[i];
        out[i + 4] = h ? s[i] : r[i];
    }
    wmma_half16 res;
    __builtin_memcpy(&res, out, 32);
    return res;
}

__device__ __forceinline__ wmma_float8 wmma_acc_11_to_12(wmma_float8 c) {
    const int h = (threadIdx.x & 31) >> 4;
    wmma_float8 out;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const float send = h ? c[k] : c[k + 4];
        const float recv = wmma_xor16_f32(send);
        const float keep = h ? c[k + 4] : c[k];
        out[2 * k] = h ? recv : keep;
        out[2 * k + 1] = h ? keep : recv;
    }
    return out;
}

__device__ __forceinline__ wmma_float8 wmma_acc_12_to_11(wmma_float8 c) {
    const int h = (threadIdx.x & 31) >> 4;
    wmma_float8 out;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const float send = h ? c[2 * k] : c[2 * k + 1];
        const float recv = wmma_xor16_f32(send);
        const float keep = h ? c[2 * k + 1] : c[2 * k];
        out[k] = h ? recv : keep;
        out[k + 4] = h ? keep : recv;
    }
    return out;
}

__device__ __forceinline__ wmma_float8 wmma_f16_w32(wmma_half8 a, wmma_half8 b, wmma_float8 acc) {
    const wmma_half16 a16 = wmma_half8_to_16(a);
    const wmma_half16 b16 = wmma_half8_to_16(b);
    wmma_float8 c11 = wmma_acc_12_to_11(acc);
    c11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a16, b16, c11);
    return wmma_acc_11_to_12(c11);
}
using wmma_bf16x16 = short __attribute__((ext_vector_type(16)));

template <class Bf8>
__device__ __forceinline__ wmma_bf16x16 wmma_bf8_to_16(Bf8 v) {
    const int h = (threadIdx.x & 31) >> 4;
    int s[4], r[4], out[8];
    __builtin_memcpy(s, &v, 16);
#pragma unroll
    for (int i = 0; i < 4; i++) r[i] = wmma_xor16_i32(s[i]);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        out[i] = h ? r[i] : s[i];
        out[i + 4] = h ? s[i] : r[i];
    }
    wmma_bf16x16 res;
    __builtin_memcpy(&res, out, 32);
    return res;
}

template <class Bf8>
__device__ __forceinline__ wmma_float8 wmma_bf16_w32(Bf8 a, Bf8 b, wmma_float8 acc) {
    const wmma_bf16x16 a16 = wmma_bf8_to_16(a);
    const wmma_bf16x16 b16 = wmma_bf8_to_16(b);
    wmma_float8 c11 = wmma_acc_12_to_11(acc);
    c11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a16, b16, c11);
    return wmma_acc_11_to_12(c11);
}
#else
__device__ __forceinline__ int wmma_row(int kh, int e) { return kh + e; }

__device__ __forceinline__ wmma_float8 wmma_f16_w32(wmma_half8 a, wmma_half8 b, wmma_float8 acc) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, acc);
}
template <class Bf8>
__device__ __forceinline__ wmma_float8 wmma_bf16_w32(Bf8 a, Bf8 b, wmma_float8 acc) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, acc);
}
#endif

}  // namespace tona::gpu
