// Exact O(N) 4-pass 8-bit radix-select for Kolibri 1.1 sparse top-k selection on HIP.
// Shared by the decode megakernel (reusing c.sm LDS) and the prefill sparse selector.
#pragma once

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace tona::gpu::kolibri {

struct RadixSmem {
    uint32_t hist[256];
    uint32_t prefix;
    int rem;
    int out_n;
    int valid;
    uint8_t hit[512];
};

__device__ __forceinline__ uint32_t float_order_key(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ uint8_t radix_classify(const float* sc, int idx, int hi, uint32_t thresh) {
    if (idx >= hi || !(sc[idx] > -INFINITY)) return 0;
    const uint32_t key = float_order_key(sc[idx]);
    return (key > thresh) ? 2 : ((key == thresh) ? 1 : 0);
}

__device__ __forceinline__ void radix_pick_bin(RadixSmem& sm, int shift) {
    int acc = 0;
    for (int bin = 255; bin >= 0; --bin) {
        const int c = (int)sm.hist[bin];
        if (acc + c >= sm.rem) {
            sm.rem -= acc;
            sm.prefix |= ((uint32_t)bin << shift);
            break;
        }
        acc += c;
    }
}

// Finds the 32-bit order key of the k-th largest finite score in [lo, hi) in O(N) using all threads in the block.
// On return, sm.prefix holds the threshold key and sm.rem holds how many ties equal to sm.prefix should be taken.
__device__ __forceinline__ void radix_find_topk_thresh(const float* sc, int lo, int hi, int k, RadixSmem& sm) {
    const int tid = (int)threadIdx.x;
    const int nt = (int)blockDim.x;
    if (tid == 0) sm.prefix = 0u, sm.rem = k, sm.valid = 0;
    __syncthreads();
    int total = 0;
    for (int i = lo + tid; i < hi; i += nt) total += (sc[i] > -INFINITY) ? 1 : 0;
    if (total) atomicAdd(&sm.valid, total);
    __syncthreads();
    if (sm.valid <= k) {
        if (tid == 0) sm.prefix = 0u, sm.rem = 0;
        __syncthreads();
        return;
    }
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = tid; b < 256; b += nt) sm.hist[b] = 0u;
        __syncthreads();
        const uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        const uint32_t pref = sm.prefix;
        for (int i = lo + tid; i < hi; i += nt) {
            const float v = sc[i];
            if (v > -INFINITY) {
                const uint32_t key = float_order_key(v);
                if ((key & mask) == pref) atomicAdd(&sm.hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) radix_pick_bin(sm, shift);
        __syncthreads();
    }
}

__device__ __forceinline__ void radix_mark_mask(const float* sc, int lo, int hi, uint8_t* mask, RadixSmem& sm) {
    const int tid = (int)threadIdx.x;
    const int nt = (int)blockDim.x;
    const uint32_t thresh = sm.prefix;
    for (int base = lo; base < hi; base += nt) {
        sm.hit[tid] = radix_classify(sc, base + tid, hi, thresh);
        __syncthreads();
        if (tid == 0) {
            for (int t = 0; t < nt && base + t < hi; ++t) {
                const uint8_t c = sm.hit[t];
                if (c == 2 || (c == 1 && sm.rem > 0)) {
                    mask[base + t] = 1;
                    if (c == 1) --sm.rem;
                }
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void radix_emit_cells(const float* sc, int lo, int hi, int32_t* cb, RadixSmem& sm) {
    const int tid = (int)threadIdx.x;
    const int nt = (int)blockDim.x;
    const uint32_t thresh = sm.prefix;
    for (int base = lo; base < hi; base += nt) {
        sm.hit[tid] = radix_classify(sc, base + tid, hi, thresh);
        __syncthreads();
        if (tid == 0) {
            for (int t = 0; t < nt && base + t < hi; ++t) {
                const uint8_t c = sm.hit[t];
                if (c == 2 || (c == 1 && sm.rem > 0)) {
                    cb[sm.out_n++] = base + t;
                    if (c == 1) --sm.rem;
                }
            }
        }
        __syncthreads();
    }
}

}  // namespace tona::gpu::kolibri
