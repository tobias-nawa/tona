// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Exact O(N) 3-pass 11-bit parallel radix-select with wave-ballot emit for Kolibri 1.1 on HIP.
// Shared by the decode megakernel (512 threads, reusing c.sm LDS) and the prefill sparse selector (256 threads).
#pragma once

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace tona::gpu::kolibri {

inline constexpr int kRadixBins = 2048;
inline constexpr int kRadixMaxWaves = 16;

struct RadixSmem {
    uint32_t hist[kRadixBins];
    int wave_sum[kRadixMaxWaves];
    int wave_gt[kRadixMaxWaves];
    int wave_eq[kRadixMaxWaves];
    uint32_t prefix;
    int rem;
    int out_n;
    int valid;
    int pick[2];
};

__device__ __forceinline__ uint32_t float_order_key(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ int radix_wave_sum(int v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

__device__ __forceinline__ void radix_pick_bin(RadixSmem& sm, int shift) {
    const int tid = (int)threadIdx.x, nt = (int)blockDim.x;
    const int nw = nt >> 5, w = tid >> 5, lane = tid & 31;
    const int per = kRadixBins / nt;
    int mine = 0;
    for (int b = 0; b < per; ++b) mine += (int)sm.hist[tid * per + b];
    int x = mine;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_down(x, off, 32);
        if (lane + off < 32) x += y;
    }
    if (lane == 0) sm.wave_sum[w] = x;
    __syncthreads();
    int above = x - mine;
    for (int j = w + 1; j < nw; ++j) above += sm.wave_sum[j];
    if (above < sm.rem && sm.rem <= above + mine) {
        int cum = above;
        for (int b = per - 1; b >= 0; --b) {
            const int c = (int)sm.hist[tid * per + b];
            if (cum < sm.rem && sm.rem <= cum + c) {
                sm.pick[0] = tid * per + b;
                sm.pick[1] = sm.rem - cum;
                break;
            }
            cum += c;
        }
    }
    __syncthreads();
    if (tid == 0) sm.prefix |= ((uint32_t)sm.pick[0] << shift), sm.rem = sm.pick[1];
    __syncthreads();
}

// Finds the 32-bit order key of the k-th largest finite score in [lo, hi) in 3 parallel 11/11/10-bit passes.
__device__ __forceinline__ void radix_find_topk_thresh(const float* sc, int lo, int hi, int k, RadixSmem& sm) {
    static constexpr int kShift[3] = {21, 10, 0};
    static constexpr uint32_t kMask[3] = {2047u, 2047u, 1023u};
    const int tid = (int)threadIdx.x, nt = (int)blockDim.x;
    if (tid == 0) sm.prefix = 0u, sm.rem = k, sm.valid = 0;
    __syncthreads();
    int total = 0;
    for (int i = lo + tid; i < hi; i += nt) total += (sc[i] > -INFINITY) ? 1 : 0;
    total = radix_wave_sum(total);
    if ((tid & 31) == 0 && total) atomicAdd(&sm.valid, total);
    __syncthreads();
    if (sm.valid <= k) {
        if (tid == 0) sm.prefix = 0u, sm.rem = 0;
        __syncthreads();
        return;
    }
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = kShift[pass];
        const uint32_t dmask = kMask[pass];
        const uint32_t keep = pass == 0 ? 0u : (~0u << kShift[pass - 1]);
        const uint32_t pref = sm.prefix;
        for (int b = tid; b < kRadixBins; b += nt) sm.hist[b] = 0u;
        __syncthreads();
        for (int i = lo + tid; i < hi; i += nt) {
            const float v = sc[i];
            if (v > -INFINITY) {
                const uint32_t key = float_order_key(v);
                if ((key & keep) == pref) atomicAdd(&sm.hist[(key >> shift) & dmask], 1u);
            }
        }
        __syncthreads();
        radix_pick_bin(sm, shift);
    }
}

struct RadixWaveRange {
    int s0, s1, out, eq_left;
};

__device__ __forceinline__ RadixWaveRange radix_count_waves(const float* sc, int lo, int hi, RadixSmem& sm) {
    const int tid = (int)threadIdx.x, nt = (int)blockDim.x;
    const int nw = nt >> 5, w = tid >> 5, lane = tid & 31;
    const int n = hi - lo;
    const int stripe = ((n + nw - 1) / nw + 31) & ~31;
    const int s0 = lo + (w * stripe < n ? w * stripe : n);
    const int s1 = lo + ((w + 1) * stripe < n ? (w + 1) * stripe : n);
    const uint32_t thresh = sm.prefix;
    int gt = 0, eq = 0;
    for (int i = s0 + lane; i < s1; i += 32) {
        const float v = sc[i];
        if (v > -INFINITY) {
            const uint32_t key = float_order_key(v);
            gt += (key > thresh);
            eq += (key == thresh);
        }
    }
    gt = radix_wave_sum(gt);
    eq = radix_wave_sum(eq);
    if (lane == 0) sm.wave_gt[w] = gt, sm.wave_eq[w] = eq;
    __syncthreads();
    int out = 0, eq_before = 0;
    const int need_eq = sm.rem;
    for (int j = 0; j < w; ++j) {
        const int take_eq =
            need_eq > eq_before ? (need_eq - eq_before < sm.wave_eq[j] ? need_eq - eq_before : sm.wave_eq[j]) : 0;
        out += sm.wave_gt[j] + take_eq;
        eq_before += sm.wave_eq[j];
    }
    const int eq_left = need_eq > eq_before ? need_eq - eq_before : 0;
    return {s0, s1, out, eq_left};
}

__device__ __forceinline__ void radix_mark_mask(const float* sc, int lo, int hi, uint8_t* mask, RadixSmem& sm) {
    RadixWaveRange r = radix_count_waves(sc, lo, hi, sm);
    const int lane = (int)threadIdx.x & 31;
    const uint32_t thresh = sm.prefix, below = (1u << lane) - 1u;
    for (int base = r.s0; base < r.s1; base += 32) {
        const int idx = base + lane;
        const bool ok = idx < r.s1 && sc[idx] > -INFINITY;
        const uint32_t key = ok ? float_order_key(sc[idx]) : 0u;
        const bool eq = ok && key == thresh;
        const uint32_t me = (uint32_t)__ballot(eq);
        const bool take = (ok && key > thresh) || (eq && (int)__popc(me & below) < r.eq_left);
        if (take) mask[idx] = 1;
        const int eq_cnt = (int)__popc(me);
        r.eq_left = r.eq_left > eq_cnt ? r.eq_left - eq_cnt : 0;
    }
    __syncthreads();
}

__device__ __forceinline__ void radix_emit_cells(const float* sc, int lo, int hi, int32_t* cb, RadixSmem& sm) {
    RadixWaveRange r = radix_count_waves(sc, lo, hi, sm);
    const int tid = (int)threadIdx.x, lane = tid & 31, nw = (int)blockDim.x >> 5;
    const uint32_t thresh = sm.prefix, below = (1u << lane) - 1u;
    int dst = sm.out_n + r.out;
    for (int base = r.s0; base < r.s1; base += 32) {
        const int idx = base + lane;
        const bool ok = idx < r.s1 && sc[idx] > -INFINITY;
        const uint32_t key = ok ? float_order_key(sc[idx]) : 0u;
        const bool eq = ok && key == thresh;
        const uint32_t me = (uint32_t)__ballot(eq);
        const bool take = (ok && key > thresh) || (eq && (int)__popc(me & below) < r.eq_left);
        const uint32_t mt = (uint32_t)__ballot(take);
        if (take) cb[dst + (int)__popc(mt & below)] = idx;
        dst += (int)__popc(mt);
        const int eq_cnt = (int)__popc(me);
        r.eq_left = r.eq_left > eq_cnt ? r.eq_left - eq_cnt : 0;
    }
    __syncthreads();
    if (tid == 0) {
        int tot_gt = 0, tot_eq = 0;
        for (int j = 0; j < nw; ++j) tot_gt += sm.wave_gt[j], tot_eq += sm.wave_eq[j];
        sm.out_n += tot_gt + (sm.rem < tot_eq ? sm.rem : tot_eq);
    }
    __syncthreads();
}

}  // namespace tona::gpu::kolibri
