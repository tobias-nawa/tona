// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Wave-per-16-row WMMA FlashAttention for mistral3 FP16 KV caches: reuses fattn_wave.h's register-resident
// S^T = K Q^T / online softmax / O^T = V^T P^T pipeline, staging FP16 K and V^T directly with half8 loads.
#include <algorithm>
#include <cmath>

#include "backends/hip/kernels/fattn_wave.h"
#include "backends/hip/models/ministral3/kernels.h"
#include "backends/hip/models/ministral3/kv8_read.h"
#include "base/env.h"

namespace tona::gpu::ministral3 {
namespace {

using fa::half8;

// Stage FP16 K and V^T for cells [c0, c0 + cn) into LDS (zeros beyond cn).
template <int HD, int CCB, int THREADS>
__device__ __forceinline__ void stage_f16(const AttnArgs& a, int kvh, _Float16* Ks, _Float16* Vt, int64_t c0, int cn) {
    using G = fw::Geo<HD, CCB>;
    constexpr int GROUPS = HD / 8, ITEMS = CCB * GROUPS;
    static_assert(ITEMS % THREADS == 0, "every thread stages the same number of items");
#pragma unroll
    for (int i = 0; i < ITEMS / THREADS; i++) {
        const int it = threadIdx.x + i * THREADS;
        const int cc = it % CCB, gq = it / CCB;
        half8 kh8 = {}, vh8 = {};
        if (cc < cn && a.kv8) {
            const uint8_t* const r = kv8_row(a, c0 + cc);
            const Kv8Half8 k8 = kv8_load8_f16(r, a, kvh, false, gq * 8), v8 = kv8_load8_f16(r, a, kvh, true, gq * 8);
            kh8 = *reinterpret_cast<const half8*>(&k8);
            vh8 = *reinterpret_cast<const half8*>(&v8);
        } else if (cc < cn) {
            const int64_t off = ((c0 + cc) * a.nkv + kvh) * HD + gq * 8;
            kh8 = *reinterpret_cast<const half8*>(a.kc + off);
            vh8 = *reinterpret_cast<const half8*>(a.vc + off);
        }
        *reinterpret_cast<half8*>(&Ks[cc * G::LQ + gq * 8]) = kh8;
#pragma unroll
        for (int j = 0; j < 8; j++) Vt[(gq * 8 + j) * G::VS + cc] = vh8[j];
    }
}

template <int HD, int G, int W, int CCB>
__global__ void __launch_bounds__(W * 32) k_m3_fattn_wave(AttnArgs a, float scale) {
    constexpr int TT = 16 / G, THREADS = W * 32;
    using Geo = fw::Geo<HD, CCB>;
    __shared__ __attribute__((aligned(16))) _Float16 sm[Geo::BYTES / 2];
    _Float16* const Ks = sm;
    _Float16* const Vt = sm + CCB * Geo::LQ;
    const int ntile = (a.nt + TT * W - 1) / (TT * W);
    const int tile = ntile - 1 - (int)blockIdx.x / a.nkv, kvh = (int)blockIdx.x % a.nkv, tb = tile * TT * W;
    const int lane = (int)threadIdx.x % 32, w = (int)threadIdx.x / 32, r16 = lane & 15, kh = (lane >> 4) * 8;
    const int t0 = tb + w * TT, tok = t0 + r16 / G;
    const bool row_ok = tok < a.nt;
    fw::State<HD> s;
    fw::load_q<HD>(s, row_ok ? a.q + ((int64_t)tok * a.nh + kvh * G + r16 % G) * HD : nullptr, scale, lane);
    const int64_t n_keys = a.pos0 + std::min(tb + TT * W, a.nt);
    const int64_t wave_last = t0 < a.nt ? a.pos0 + std::min(t0 + TT, a.nt) - 1 : -1;
    const int64_t row_pos = a.pos0 + tok;
    for (int64_t c0 = 0; c0 < n_keys; c0 += CCB) {
        const int cn = (int)std::min<int64_t>(CCB, n_keys - c0);
        lds_sync();
        stage_f16<HD, CCB, THREADS>(a, kvh, Ks, Vt, c0, cn);
        lds_sync();
#pragma unroll
        for (int sub = 0; sub < CCB / 16; sub++) {
            const int64_t cb = c0 + sub * 16;
            if (cb >= c0 + cn || cb > wave_last) continue;
            const int valid = row_ok ? (int)std::min<int64_t>(std::max<int64_t>(row_pos - cb + 1, 0), 16) : 0;
            float m = s.m, l = s.l, al = 1.0f;
            const half8 pb = fw::softmax(fw::scores<HD, CCB>(s, Ks, sub, lane), valid, m, l, al, lane);
            s.m = m, s.l = l;
            fw::accumulate<HD, CCB>(s, Vt, sub, pb, al, lane);
        }
    }
    if (!row_ok) return;
    const int64_t base = ((int64_t)tok * a.nh + kvh * G + r16 % G) * HD;
    const float inv_l = s.l > 0.0f ? 1.0f / s.l : 0.0f;
#pragma unroll
    for (int d = 0; d < HD / 16; d++) {
#pragma unroll
        for (int e = 0; e < 8; e++) {
            const int64_t i = base + 16 * d + tona::gpu::wmma_row(kh, e);
            const float ov = s.acc[d][e] * inv_l;
            if (a.out) a.out[i] = ov;
            if (a.out16) a.out16[i] = (_Float16)ov;
        }
    }
}

template <int HD, int G>
void launch_m3_wave(const AttnArgs& a, hipStream_t st) {
    constexpr int TT = 16 / G, W = 16, CCB = HD == 128 ? 64 : 32;
    const unsigned grid = (unsigned)((a.nt + TT * W - 1) / (TT * W) * a.nkv);
    const float scale = 1.0f / std::sqrt((float)HD);
    k_m3_fattn_wave<HD, G, W, CCB><<<grid, W * 32, 0, st>>>(a, scale);
}

}  // namespace

bool launch_attn_prefill_wmma(const AttnArgs& a, hipStream_t st) {
    static const bool legacy = tona::env::flag("TONA_M3_FATTN_LEGACY");
    if (legacy || a.hd != 128 || a.nkv <= 0 || a.nh % a.nkv != 0) return false;
    switch (a.nh / a.nkv) {
        case 1:
            launch_m3_wave<128, 1>(a, st);
            return true;
        case 2:
            launch_m3_wave<128, 2>(a, st);
            return true;
        case 4:
            launch_m3_wave<128, 4>(a, st);
            return true;
        case 8:
            launch_m3_wave<128, 8>(a, st);
            return true;
        case 16:
            launch_m3_wave<128, 16>(a, st);
            return true;
        default:
            return false;
    }
}

}  // namespace tona::gpu::ministral3
