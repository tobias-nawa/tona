// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Causal FlashAttention for Granite Docling V2 FP16 KV caches:
// - hd == 128 (2B preset): WMMA FlashAttention via fattn_wave.h using Granite muP attention_multiplier.
// - hd == 64 (500M preset): Wave32 register-resident online-softmax FlashAttention sharing LDS K/V across GQA heads.
#include <algorithm>
#include <cmath>

#include "backends/hip/kernels/fattn_wave.h"
#include "backends/hip/models/granite_docling/kernels.h"
#include "base/env.h"

namespace tona::gpu::granite_docling {
namespace {

using fa::half8;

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
        if (cc < cn) {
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
__global__ void __launch_bounds__(W * 32) k_gd_fattn_wave(AttnArgs a) {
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
    fw::load_q<HD>(s, row_ok ? a.q + ((int64_t)tok * a.nh + kvh * G + r16 % G) * HD : nullptr, a.attn_scale, lane);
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

template <int G, int W, int CCB>
__global__ void __launch_bounds__(W * 32) k_gd_fattn_hd64(AttnArgs a) {
    constexpr int HD = 64, TT = W / G, STRIDE = 72;  // 72 halfs = 144 B (16-byte aligned, avoids LDS bank conflicts)
    __shared__ __attribute__((aligned(16))) _Float16 Ks[CCB][STRIDE];
    __shared__ __attribute__((aligned(16))) _Float16 Vs[CCB][STRIDE];
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, w = tid >> 5;
    const int ntile = (a.nt + TT - 1) / TT;
    const int tile = ntile - 1 - (int)blockIdx.x / a.nkv;
    const int kvh = (int)blockIdx.x % a.nkv;
    const int tb = tile * TT;
    const int tok = tb + w / G;
    const int qh = kvh * G + w % G;
    const bool row_ok = tok < a.nt;
    float q0 = 0.0f, q1 = 0.0f;
    if (row_ok) {
        const float* qp = a.q + ((int64_t)tok * a.nh + qh) * HD;
        q0 = qp[lane] * a.attn_scale;
        q1 = qp[lane + 32] * a.attn_scale;
    }
    const int64_t n_keys = a.pos0 + std::min(tb + TT, a.nt);
    const int64_t row_pos = a.pos0 + tok;
    float m = -__builtin_inff(), l = 0.0f, acc0 = 0.0f, acc1 = 0.0f;
    const int stage_cc = tid >> 3, stage_gq = tid & 7;  // 256 threads = 32 rows * 8 half8 groups
    for (int64_t c0 = 0; c0 < n_keys; c0 += CCB) {
        const int cn = (int)std::min<int64_t>(CCB, n_keys - c0);
        half8 kh8 = {}, vh8 = {};
        if (stage_cc < cn) {
            const int64_t off = ((c0 + stage_cc) * a.nkv + kvh) * HD + stage_gq * 8;
            kh8 = *reinterpret_cast<const half8*>(a.kc + off);
            vh8 = *reinterpret_cast<const half8*>(a.vc + off);
        }
        *reinterpret_cast<half8*>(&Ks[stage_cc][stage_gq * 8]) = kh8;
        *reinterpret_cast<half8*>(&Vs[stage_cc][stage_gq * 8]) = vh8;
        __syncthreads();
        if (row_ok) {
            const int lim = (int)std::min<int64_t>(cn, row_pos - c0 + 1);
            for (int cc = 0; cc < lim; ++cc) {
                float dot = q0 * (float)Ks[cc][lane] + q1 * (float)Ks[cc][lane + 32];
                for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor(dot, o, 32);
                const float mn = fmaxf(m, dot);
                const float al = l > 0.0f ? expf(m - mn) : 0.0f;
                const float p = expf(dot - mn);
                acc0 = acc0 * al + p * (float)Vs[cc][lane];
                acc1 = acc1 * al + p * (float)Vs[cc][lane + 32];
                l = l * al + p;
                m = mn;
            }
        }
        __syncthreads();
    }
    if (!row_ok) return;
    const int64_t base = ((int64_t)tok * a.nh + qh) * HD;
    const float inv_l = l > 0.0f ? 1.0f / l : 0.0f;
    const float o0 = acc0 * inv_l, o1 = acc1 * inv_l;
    if (a.out) a.out[base + lane] = o0, a.out[base + lane + 32] = o1;
    if (a.out16) a.out16[base + lane] = (_Float16)o0, a.out16[base + lane + 32] = (_Float16)o1;
}

template <int G>
void launch_gd_wave128(const AttnArgs& a, hipStream_t st) {
    constexpr int TT = 16 / G, W = 16, CCB = 64;
    const unsigned grid = (unsigned)((a.nt + TT * W - 1) / (TT * W) * a.nkv);
    k_gd_fattn_wave<128, G, W, CCB><<<grid, W * 32, 0, st>>>(a);
}

template <int G>
void launch_gd_wave64(const AttnArgs& a, hipStream_t st) {
    constexpr int W = 8, TT = W / G, CCB = 32;
    const unsigned grid = (unsigned)((a.nt + TT - 1) / TT * a.nkv);
    k_gd_fattn_hd64<G, W, CCB><<<grid, W * 32, 0, st>>>(a);
}

bool launch_hd128(const AttnArgs& a, int g, hipStream_t st) {
    if (g == 1) return launch_gd_wave128<1>(a, st), true;
    if (g == 2) return launch_gd_wave128<2>(a, st), true;
    if (g == 4) return launch_gd_wave128<4>(a, st), true;
    if (g == 8) return launch_gd_wave128<8>(a, st), true;
    if (g == 16) return launch_gd_wave128<16>(a, st), true;
    return false;
}

bool launch_hd64(const AttnArgs& a, int g, hipStream_t st) {
    if (g == 1) return launch_gd_wave64<1>(a, st), true;
    if (g == 2) return launch_gd_wave64<2>(a, st), true;
    if (g == 4) return launch_gd_wave64<4>(a, st), true;
    if (g == 8) return launch_gd_wave64<8>(a, st), true;
    return false;
}

}  // namespace

bool launch_attn_prefill_fast(const AttnArgs& a, hipStream_t st) {
    static const bool legacy = tona::env::flag("TONA_GD_FATTN_LEGACY");
    if (legacy || a.nkv <= 0 || a.nh % a.nkv != 0) return false;
    const int g = a.nh / a.nkv;
    if (a.hd == 128) return launch_hd128(a, g, st);
    if (a.hd == 64) return launch_hd64(a, g, st);
    return false;
}

}  // namespace tona::gpu::granite_docling
