// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// K and V rows of Inkling-2-Mini into the int8 cache of a global visit (models/kv_int8.h). One wave takes one group of
// 32 values: the wave's maximum gives the scale, each lane rounds its value. The fused decode kernel (decode_fused.hip)
// writes the same way through kv8_store_wave.
#include "backends/hip/runtime/inkling/kernels.h"
#include "backends/hip/runtime/inkling/kv8_write.h"

namespace tona::gpu::inkling {

namespace {

constexpr int kThreads = 256;

// Block (t, job): the K (job 0) or the V (job 1) row of token t; thread i takes value i, so each wave holds one group
__global__ void __launch_bounds__(kThreads) k_kv8_write(Kv8Write a) {
    const bool is_v = blockIdx.y != 0;
    const int64_t pos = (a.pos_dev ? *a.pos_dev : a.pos0) + blockIdx.x;
    const int n = a.n_heads * a.head_dim;
    const float* rows = (is_v ? a.v_rows : a.k_rows) + (int64_t)blockIdx.x * n;
    uint8_t* row = a.cache + pos * tona::kv8::row_bytes(a.n_heads, a.head_dim, a.kv8_fmt);
    for (int i0 = 0; i0 < n; i0 += kThreads) {
        const int i = i0 + (int)threadIdx.x;
        kv8_store_wave(
            i < n ? rows[i] : 0.0f,
            {row, a.n_heads, a.head_dim, i / a.head_dim, is_v, a.kv8_lv.at(is_v, pos), a.kv8_lv.rot, a.kv8_fmt},
            i % a.head_dim, i < n);
    }
}

}  // namespace

void kv8_write(const Kv8Write& a, hipStream_t s) {
    hipLaunchKernelGGL(k_kv8_write, dim3(a.tokens, 2), dim3(kThreads), 0, s, a);
}

}  // namespace tona::gpu::inkling
