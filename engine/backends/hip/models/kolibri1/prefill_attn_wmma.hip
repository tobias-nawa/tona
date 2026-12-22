// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// WMMA prefill attention and sparse-indexer scoring for Kolibri 1.1 (head_dim = 128, G = nh/nkv <= 16):
// 1. k_kolibri_sliding_wmma: 8 waves/block (1 token x G heads per wave), staging 64 FP16 KV cells in LDS.
// 2. k_kolibri_sparse_score_wmma: 8 waves/block, staging 64 NVFP4 keys as exact FP16 in LDS for WMMA scoring.
// 3. k_kolibri_sparse_attn_wmma: 4 waves/block (1 wave per KV head kvh=0..3), compacting sel into LDS and
//    staging 16 NVFP4 K/V heads into a 24 KB union buffer for WMMA scoring and accumulation.
#include <algorithm>
#include <cmath>

#include "backends/hip/kernels/fattn_wave.h"
#include "backends/hip/models/kolibri1/nvfp4_dev.h"
#include "backends/hip/models/kolibri1/prefill.h"
#include "base/env.h"

namespace tona::gpu {
namespace {

using fa::float8;
using fa::half8;

constexpr int kKolSink = 8;
constexpr int kKolRecent = 128;
constexpr int kKolRouteMax = 12;

struct WinRange {
    int64_t cb, lo, hi;
};

struct SoftState {
    float m, l, al;
};

// Online softmax for a 16-cell step [r.cb, r.cb + 16) masking cells outside [r.lo, r.hi].
__device__ __forceinline__ half8 softmax_window(float8 v, WinRange r, SoftState& st, int lane) {
    const int kh = (lane >> 4) * 8;
    float mx = -INFINITY;
#pragma unroll
    for (int e = 0; e < 8; e++) {
        const int64_t p = r.cb + kh + e;
        if (p < r.lo || p > r.hi) v[e] = -INFINITY;
        mx = fmaxf(mx, v[e]);
    }
    mx = fmaxf(st.m, fmaxf(mx, fw::xor16(mx)));
    float8 p;
#pragma unroll
    for (int e = 0; e < 8; e++) p[e] = v[e] > -INFINITY ? __expf(v[e] - mx) : 0.0f;
    float8 t, u, w;
#pragma unroll
    for (int e = 0; e < 8; e++) t[e] = p[e] + fw::xor16(p[e]);
#pragma unroll
    for (int e = 0; e < 8; e++) u[e] = t[e] + t[e ^ 4];
#pragma unroll
    for (int e = 0; e < 8; e++) w[e] = u[e] + u[e ^ 2];
    const float sum = w[0] + w[1];
    st.al = st.m > -INFINITY ? __expf(st.m - mx) : 0.0f;
    st.m = mx, st.l = st.l * st.al + sum;
    half8 pb;
#pragma unroll
    for (int e = 0; e < 8; e++) pb[e] = (_Float16)p[e];
    return pb;
}

// Decode one 128-dim NVFP4 head (72 bytes) into 128 _Float16 values across 4 lanes (sub = 0..3 -> 32 values each).
// Every NVFP4 value (E2M1 * E4M3) is represented without rounding error in FP16.
__device__ __forceinline__ void nvfp4_unpack_sub32(const uint8_t* head, int sub, half8 (&out)[4]) {
    const uint8_t* const sc_ptr = head + 64;
    const uint32_t* const words = reinterpret_cast<const uint32_t*>(head + sub * 16);
#pragma unroll
    for (int b = 0; b < 2; b++) {
        const float sc = kolibri::e4m3_decode(sc_ptr[sub * 2 + b]);
        const uint32_t w0 = words[2 * b], w1 = words[2 * b + 1];
        half8 h0, h1;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const uint8_t pa = (uint8_t)(w0 >> (8 * i)), pb = (uint8_t)(w1 >> (8 * i));
            h0[2 * i] = (_Float16)(kolibri::e2m1_decode(pa & 0x0fu) * sc);
            h0[2 * i + 1] = (_Float16)(kolibri::e2m1_decode(pa >> 4) * sc);
            h1[2 * i] = (_Float16)(kolibri::e2m1_decode(pb & 0x0fu) * sc);
            h1[2 * i + 1] = (_Float16)(kolibri::e2m1_decode(pb >> 4) * sc);
        }
        out[2 * b] = h0;
        out[2 * b + 1] = h1;
    }
}

template <int CCB, int THREADS>
__device__ __forceinline__ void stage_sliding_kv(const KolibriSlidingPfArgs& a, int kvh, _Float16* Ks, _Float16* Vt,
                                                 int64_t c0, int cn) {
    using Geo = fw::Geo<128, CCB>;
    constexpr int GROUPS = 16, ITEMS = CCB * GROUPS;
#pragma unroll
    for (int i = 0; i < ITEMS / THREADS; i++) {
        const int it = (int)threadIdx.x + i * THREADS;
        const int cc = it % CCB, gq = it / CCB;
        half8 kh8 = {}, vh8 = {};
        if (cc < cn) {
            const int64_t p = c0 + cc;
            if (p < a.pos0) {
                const int64_t slot = p % a.rcap;
                kh8 = *reinterpret_cast<const half8*>(a.ring + (slot * 2 * a.nkv + kvh) * 128 + gq * 8);
                vh8 = *reinterpret_cast<const half8*>(a.ring + (slot * 2 * a.nkv + a.nkv + kvh) * 128 + gq * 8);
            } else {
                const int64_t rel = p - a.pos0;
                const float4* const kf4 = reinterpret_cast<const float4*>(a.k + (rel * a.nkv + kvh) * 128 + gq * 8);
                const float4* const vf4 = reinterpret_cast<const float4*>(a.v + (rel * a.nkv + kvh) * 128 + gq * 8);
                const float4 ka = kf4[0], kb = kf4[1], va = vf4[0], vb = vf4[1];
                kh8 = {(_Float16)ka.x, (_Float16)ka.y, (_Float16)ka.z, (_Float16)ka.w,
                       (_Float16)kb.x, (_Float16)kb.y, (_Float16)kb.z, (_Float16)kb.w};
                vh8 = {(_Float16)va.x, (_Float16)va.y, (_Float16)va.z, (_Float16)va.w,
                       (_Float16)vb.x, (_Float16)vb.y, (_Float16)vb.z, (_Float16)vb.w};
            }
        }
        *reinterpret_cast<half8*>(&Ks[cc * Geo::LQ + gq * 8]) = kh8;
#pragma unroll
        for (int j = 0; j < 8; j++) Vt[(gq * 8 + j) * Geo::VS + cc] = vh8[j];
    }
}

__global__ void __launch_bounds__(256) k_kolibri_sliding_wmma(KolibriSlidingPfArgs a) {
    constexpr int W = 8, CCB = 64, THREADS = W * 32;
    using Geo = fw::Geo<128, CCB>;
    __shared__ __attribute__((aligned(16))) _Float16 sm[Geo::BYTES / 2];
    _Float16* const Ks = sm;
    _Float16* const Vt = sm + CCB * Geo::LQ;
    const int G = a.nh / a.nkv;
    const int tb = ((int)blockIdx.x / a.nkv) * W, kvh = (int)blockIdx.x % a.nkv;
    const int lane = (int)threadIdx.x & 31, w = (int)threadIdx.x >> 5;
    const int r16 = lane & 15, kh = (lane >> 4) * 8;
    const int tok = tb + w;
    const bool row_ok = tok < a.n && r16 < G;
    fw::State<128> s;
    const float* const qr = row_ok ? a.q + ((int64_t)tok * a.nh + kvh * G + r16) * 128 : nullptr;
    fw::load_q<128>(s, qr, rsqrtf(128.0f), lane);
    const int64_t row_pos = a.pos0 + tok;
    const int64_t row_lo = row_pos - a.win + 1 > 0 ? row_pos - a.win + 1 : 0;
    const int64_t k_lo = a.pos0 + tb - a.win + 1 > 0 ? a.pos0 + tb - a.win + 1 : 0;
    const int64_t k_hi = a.pos0 + std::min(tb + W, a.n) - 1;
    for (int64_t c0 = k_lo; c0 <= k_hi; c0 += CCB) {
        const int cn = (int)std::min<int64_t>(CCB, k_hi - c0 + 1);
        lds_sync();
        stage_sliding_kv<CCB, THREADS>(a, kvh, Ks, Vt, c0, cn);
        lds_sync();
#pragma unroll
        for (int sub = 0; sub < CCB / 16; sub++) {
            const int64_t cb = c0 + sub * 16;
            if (cb >= c0 + cn || cb > row_pos || cb + 15 < row_lo) continue;
            SoftState st{s.m, s.l, 1.0f};
            const half8 pb = softmax_window(fw::scores<128, CCB>(s, Ks, sub, lane), {cb, row_lo, row_pos}, st, lane);
            s.m = st.m, s.l = st.l;
            fw::accumulate<128, CCB>(s, Vt, sub, pb, st.al, lane);
        }
    }
    if (!row_ok) return;
    _Float16* const oh = a.o16 + ((int64_t)tok * a.nh + kvh * G + r16) * 128;
    const float inv_l = s.l > 0.0f ? 1.0f / s.l : 0.0f;
#pragma unroll
    for (int d = 0; d < 8; d++)
#pragma unroll
        for (int e = 0; e < 8; e++) oh[16 * d + tona::gpu::wmma_row(kh, e)] = (_Float16)(s.acc[d][e] * inv_l);
}

// Load one wave's routing queries qr[0..n_route-1] (rounded to NVFP4 -> exact FP16) into fw::State<128>.qa.
__device__ __forceinline__ void load_route_q_nvfp4(fw::State<128>& s, const KolibriSparsePfArgs& a, int b, int n_route,
                                                   uint8_t* qbuf, int lane) {
    const int r16 = lane & 15, kh = (lane >> 4) * 8;
    if (b < a.n) {
        for (int h = 0; h < n_route; h++) {
            kolibri::nvfp4_pack_head_wave(a.q + ((int64_t)b * a.nh + h) * 128, qbuf + h * kolibri::kNvfp4HeadBytes,
                                          lane);
        }
    }
    kolibri::wave_mem_fence();
    const bool valid = (b < a.n) && (r16 < n_route);
    const uint8_t* const head = valid ? qbuf + r16 * kolibri::kNvfp4HeadBytes : nullptr;
#ifdef TONA_HIP_RDNA3
    (void)kh;
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 16; j++)
            s.qa[i][j] = valid ? (_Float16)kolibri::nvfp4_read_val(head, 16 * i + j) : (_Float16)0.0f;
#else
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 8; j++)
            s.qa[i][j] = valid ? (_Float16)kolibri::nvfp4_read_val(head, 16 * i + kh + j) : (_Float16)0.0f;
#endif
}

struct ScoreRowCtx {
    float* sc_row;
    const uint8_t* pm;  // nullable: Stage-1 block mask [max_blk] when n_keys > pblks * pblk
    int b_hi, pblk;
    float inv;
};

__device__ __forceinline__ bool pool_span_any(const uint8_t* pm, int jb, int b_hi, int pblk) {
    if (!pm) return true;
    const int b_lo = jb / pblk, b_end = (std::min(jb + 16, b_hi) - 1) / pblk;
    for (int bi = b_lo; bi <= b_end; bi++)
        if (pm[bi]) return true;
    return false;
}

__device__ __forceinline__ void fill_neg_inf(float* sc_row, int jb, int b_hi, int r16, int kh) {
    if (r16 != 0) return;
#pragma unroll
    for (int e = 0; e < 8; e++)
        if (jb + kh + e < b_hi) sc_row[jb + kh + e] = -INFINITY;
}

__device__ __forceinline__ void score_wave_chunk(const fw::State<128>& s, const _Float16* Ks, int j0,
                                                 const ScoreRowCtx& rc) {
    const int lane = (int)threadIdx.x & 31, r16 = lane & 15, kh = (lane >> 4) * 8;
#pragma unroll
    for (int sub = 0; sub < 4; sub++) {
        const int jb = j0 + sub * 16;
        if (jb >= rc.b_hi) break;
        if (!pool_span_any(rc.pm, jb, rc.b_hi, rc.pblk)) {
            fill_neg_inf(rc.sc_row, jb, rc.b_hi, r16, kh);
            continue;
        }
        float8 dots = fw::scores<128, 64>(s, Ks, sub, lane);
#pragma unroll
        for (int e = 0; e < 8; e++) {
            float v = fmaxf(dots[e], 0.0f);
            v += __shfl_xor(v, 8, 32);
            v += __shfl_xor(v, 4, 32);
            v += __shfl_xor(v, 2, 32);
            v += __shfl_xor(v, 1, 32);
            if (r16 == 0 && jb + kh + e < rc.b_hi) {
                const int idx = jb + kh + e;
                rc.sc_row[idx] = (!rc.pm || rc.pm[idx / rc.pblk]) ? v * rc.inv : -INFINITY;
            }
        }
    }
}

__device__ __forceinline__ ScoreRowCtx make_score_row_ctx(const KolibriSparsePfArgs& a, int b, bool b_active,
                                                          float inv) {
    if (!b_active) return {nullptr, nullptr, 0, a.pblk, inv};
    const bool use_pool = a.pool_mask && a.pblk > 0 && a.pblks > 0 && (a.pos0 + b + 1) > (int64_t)a.pblks * a.pblk;
    return {a.scores + (int64_t)b * a.max_ctx, use_pool ? a.pool_mask + (int64_t)b * a.max_blk : nullptr,
            (int)(a.pos0 + b + 1) - kKolRecent, a.pblk, inv};
}

// Score all candidate keys [kKolSink, hi) for W = 8 tokens per block using WMMA on exact NVFP4->FP16 keys.
__global__ void __launch_bounds__(256) k_kolibri_sparse_score_wmma(KolibriSparsePfArgs a) {
    constexpr int W = 8, CCB = 64;
    using Geo = fw::Geo<128, CCB>;
    __shared__ __attribute__((aligned(16))) _Float16 Ks[CCB * Geo::LQ];
    uint8_t* const qtmp = reinterpret_cast<uint8_t*>(Ks);  // 8 * 12 * 72 = 6912 B <= 17408 B
    const int b0 = (int)blockIdx.x * W;
    const int wave = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31;
    const int b = b0 + wave;
    const int n_route = a.nh / a.nkv < kKolRouteMax ? a.nh / a.nkv : kKolRouteMax;
    const int64_t kv_stride = (int64_t)2 * a.nkv * kolibri::kNvfp4HeadBytes;
    const bool b_active = (b < a.n) && ((int)(a.pos0 + b + 1) > a.topk + kKolSink + kKolRecent);
    const int max_b = std::min(b0 + W, a.n) - 1;
    const int max_hi = (int)(a.pos0 + max_b + 1) - kKolRecent;
    if ((int)(a.pos0 + max_b + 1) <= a.topk + kKolSink + kKolRecent) return;

    fw::State<128> s;
    load_route_q_nvfp4(s, a, b_active ? b : a.n, n_route, qtmp + wave * kKolRouteMax * kolibri::kNvfp4HeadBytes, lane);
    lds_sync();

    const ScoreRowCtx rc = make_score_row_ctx(a, b, b_active, 1.0f / ((float)n_route * sqrtf(128.0f)));
    for (int j0 = kKolSink; j0 < max_hi; j0 += CCB) {
        const int cn = std::min(CCB, max_hi - j0);
        const int cc = (int)threadIdx.x >> 2, sub4 = (int)threadIdx.x & 3;
        half8 h[4] = {};
        if (cc < cn) nvfp4_unpack_sub32(a.kv + (int64_t)(j0 + cc) * kv_stride, sub4, h);
#pragma unroll
        for (int p = 0; p < 4; p++) *reinterpret_cast<half8*>(&Ks[cc * Geo::LQ + sub4 * 32 + p * 8]) = h[p];
        lds_sync();
        if (b_active) score_wave_chunk(s, Ks, j0, rc);
        lds_sync();
    }
}

__device__ __forceinline__ void stage_nvfp4_kv(const KolibriSparsePfArgs& a, int kvh, _Float16* Ks, _Float16* Vt,
                                               const int32_t* idx, int64_t c0_cn) {
    using Geo = fw::Geo<128, 64>;
    const int cn = (int)(c0_cn & 0xffffffffLL), c0 = (int)(c0_cn >> 32);
    const int64_t kv_stride = (int64_t)2 * a.nkv * kolibri::kNvfp4HeadBytes;
    const uint8_t* const k_base = a.kv + (int64_t)kvh * kolibri::kNvfp4HeadBytes;
    const uint8_t* const v_base = a.kv + (int64_t)(a.nkv + kvh) * kolibri::kNvfp4HeadBytes;
    const int cc = (int)threadIdx.x >> 2, sub4 = (int)threadIdx.x & 3;
    half8 hk[4] = {}, hv[4] = {};
    if (cc < cn) {
        const int64_t cell = idx ? (int64_t)idx[cc] : (int64_t)(c0 + cc);
        nvfp4_unpack_sub32(k_base + cell * kv_stride, sub4, hk);
        nvfp4_unpack_sub32(v_base + cell * kv_stride, sub4, hv);
    }
#pragma unroll
    for (int p = 0; p < 4; p++) {
        *reinterpret_cast<half8*>(&Ks[cc * Geo::LQ + sub4 * 32 + p * 8]) = hk[p];
#pragma unroll
        for (int j = 0; j < 8; j++) Vt[(sub4 * 32 + p * 8 + j) * Geo::VS + cc] = hv[p][j];
    }
}

// Dense-prefix NVFP4 WMMA attention for tokens with pos0 + b + 1 <= topk + sink + recent:
// 8 consecutive tokens per block share one LDS staging of 64 unpacked NVFP4 K/V cells (8x less unpack & HBM traffic).
// spill-limit: tona::gpu::k_kolibri_sparse_ vgpr=155 sgpr=0 scratch=240: WMMA tiles of 8 tokens and their K/V cells
// exceed 256 VGPRs
__global__ void __launch_bounds__(256) k_kolibri_sparse_dense_wmma(KolibriSparsePfArgs a, int n_dense) {
    constexpr int W = 8, CCB = 64;
    using Geo = fw::Geo<128, CCB>;
    __shared__ __attribute__((aligned(16))) _Float16 sm[Geo::BYTES / 2];
    _Float16* const Ks = sm;
    _Float16* const Vt = sm + CCB * Geo::LQ;
    const int G = a.nh / a.nkv;
    const int tb = ((int)blockIdx.x / a.nkv) * W, kvh = (int)blockIdx.x % a.nkv;
    const int lane = (int)threadIdx.x & 31, w = (int)threadIdx.x >> 5;
    const int r16 = lane & 15, kh = (lane >> 4) * 8;
    const int tok = tb + w;
    const bool row_ok = tok < n_dense && r16 < G;
    fw::State<128> s;
    const float* const qr = row_ok ? a.q + ((int64_t)tok * a.nh + kvh * G + r16) * 128 : nullptr;
    fw::load_q<128>(s, qr, rsqrtf(128.0f), lane);
    const int64_t n_keys = a.pos0 + std::min(tb + W, n_dense);
    const int64_t wave_last = tok < n_dense ? a.pos0 + tok : -1;
    for (int64_t c0 = 0; c0 < n_keys; c0 += CCB) {
        const int cn = (int)std::min<int64_t>(CCB, n_keys - c0);
        lds_sync();
        stage_nvfp4_kv(a, kvh, Ks, Vt, nullptr, (c0 << 32) | (int64_t)cn);
        lds_sync();
#pragma unroll
        for (int sub = 0; sub < CCB / 16; sub++) {
            const int64_t cb = c0 + sub * 16;
            if (cb >= c0 + cn || cb > wave_last) continue;
            const int valid = row_ok ? (int)std::min<int64_t>(std::max<int64_t>(wave_last - cb + 1, 0), 16) : 0;
            float rm = s.m, rl = s.l, al = 1.0f;
            const half8 pb = fw::softmax(fw::scores<128, CCB>(s, Ks, sub, lane), valid, rm, rl, al, lane);
            s.m = rm, s.l = rl;
            fw::accumulate<128, CCB>(s, Vt, sub, pb, al, lane);
        }
    }
    if (!row_ok) return;
    _Float16* const oh = a.o16 + ((int64_t)tok * a.nh + kvh * G + r16) * 128;
    const float inv_l = s.l > 0.0f ? 1.0f / s.l : 0.0f;
#pragma unroll
    for (int d = 0; d < 8; d++)
#pragma unroll
        for (int e = 0; e < 8; e++) oh[16 * d + tona::gpu::wmma_row(kh, e)] = (_Float16)(s.acc[d][e] * inv_l);
}

struct UnionSel {
    int32_t idx[256];
    uint8_t mask[256];
    int32_t cnt;
};

// Union-compacted 8-token sparse NVFP4 WMMA attention: 8 consecutive tokens share one 64-key NVFP4->FP16 LDS tile
// per KV head, cutting NVFP4 unpack and KV HBM reads ~6x while masking each wave to its exact pool_mask selection.
__device__ __forceinline__ int compact_union_keys(const KolibriSparsePfArgs& a, int tb, int j0, int max_n_keys,
                                                  UnionSel& us) {
    const int tid = (int)threadIdx.x, lane = tid & 31;
    if (tid == 0) us.cnt = 0;
    __syncthreads();
    const int j = j0 + tid;
    uint8_t m = 0;
    if (j < max_n_keys) {
        const int lim = a.topk + kKolSink + kKolRecent;
#pragma unroll
        for (int u = 0; u < 8; u++) {
            const int tok = tb + u;
            if (tok >= a.n) break;
            const int nk = (int)(a.pos0 + tok + 1);
            if (j < nk && (nk <= lim || a.sel_mask[(int64_t)tok * a.max_ctx + j] != 0)) m |= (uint8_t)(1u << u);
        }
    }
    const uint32_t bm = (uint32_t)__ballot(m != 0);
    const int w_cnt = __popc(bm);
    int w_base = 0;
    if (lane == 0 && w_cnt > 0) w_base = atomicAdd(&us.cnt, w_cnt);
    w_base = __shfl(w_base, 0, 32);
    if (m != 0) {
        const int pos = w_base + __popc(bm & ((1u << lane) - 1u));
        us.idx[pos] = j;
        us.mask[pos] = m;
    }
    __syncthreads();
    const int cnt = us.cnt;
    __syncthreads();
    return cnt;
}

__device__ __forceinline__ void sparse_sub_step(fw::State<128>& s, const _Float16* Ks, const _Float16* Vt,
                                                const uint8_t* msub, int valid, int sub_wbit) {
    const int sub = sub_wbit & 3, lane = (int)threadIdx.x & 31, kh = (lane >> 4) * 8;
    const uint8_t wbit = (uint8_t)(sub_wbit >> 2);
    uint16_t kbits = 0;
#pragma unroll
    for (int e = 0; e < 8; e++) {
        if (kh + e < valid && (msub[kh + e] & wbit)) kbits |= (uint16_t)(1u << (kh + e));
    }
    if ((kbits | __shfl_xor((int)kbits, 16, 32)) == 0) return;
    float8 dots = fw::scores<128, 64>(s, Ks, sub, lane);
#pragma unroll
    for (int e = 0; e < 8; e++)
        if (kh + e >= valid || !(msub[kh + e] & wbit)) dots[e] = -INFINITY;
    float rm = s.m, rl = s.l, al = 1.0f;
    const half8 pb = fw::softmax(dots, 16, rm, rl, al, lane);
    s.m = rm, s.l = rl;
    fw::accumulate<128, 64>(s, Vt, sub, pb, al, lane);
}

__global__ void __launch_bounds__(256) k_kolibri_sparse_attn_wmma(KolibriSparsePfArgs a, int b0) {
    constexpr int W = 8, CCB = 64;
    using Geo = fw::Geo<128, CCB>;
    __shared__ __attribute__((aligned(16))) _Float16 sm[Geo::BYTES / 2];
    __shared__ UnionSel us;
    _Float16* const Ks = sm;
    _Float16* const Vt = sm + CCB * Geo::LQ;
    const int G = a.nh / a.nkv;
    const int tb = b0 + ((int)blockIdx.x / a.nkv) * W, kvh = (int)blockIdx.x % a.nkv;
    const int lane = (int)threadIdx.x & 31, w = (int)threadIdx.x >> 5;
    const int r16 = lane & 15, kh = (lane >> 4) * 8;
    const int tok = tb + w;
    const bool row_ok = tok < a.n && r16 < G;
    fw::State<128> s;
    const float* const qr = row_ok ? a.q + ((int64_t)tok * a.nh + kvh * G + r16) * 128 : nullptr;
    fw::load_q<128>(s, qr, rsqrtf(128.0f), lane);
    const int max_n_keys = (int)(a.pos0 + std::min(tb + W, a.n));

    for (int j0 = 0; j0 < max_n_keys; j0 += 256) {
        const int cnt = compact_union_keys(a, tb, j0, max_n_keys, us);
        for (int c0 = 0; c0 < cnt; c0 += CCB) {
            const int cn = std::min(CCB, cnt - c0);
            stage_nvfp4_kv(a, kvh, Ks, Vt, us.idx + c0, (int64_t)cn);
            __syncthreads();
#pragma unroll
            for (int sub = 0; sub < CCB / 16; sub++) {
                const int s0 = sub * 16;
                // Wave-uniform guard only: all 32 lanes must enter WMMA (lanes 12..15 supply Ks[12..15])
                if (s0 < cn && tok < a.n)
                    sparse_sub_step(s, Ks, Vt, us.mask + c0 + s0, std::min(16, cn - s0), (1 << (w + 2)) | sub);
            }
            __syncthreads();
        }
    }
    if (!row_ok) return;
    _Float16* const oh = a.o16 + ((int64_t)tok * a.nh + kvh * G + r16) * 128;
    const float inv_l = s.l > 0.0f ? 1.0f / s.l : 0.0f;
#pragma unroll
    for (int d = 0; d < 8; d++)
#pragma unroll
        for (int e = 0; e < 8; e++) oh[16 * d + tona::gpu::wmma_row(kh, e)] = (_Float16)(s.acc[d][e] * inv_l);
}

}  // namespace

bool launch_kolibri_sliding_wmma(const KolibriSlidingPfArgs& a, hipStream_t st) {
    static const bool legacy = tona::env::flag("TONA_KOLIBRI_PF_LEGACY");
    if (legacy || a.nkv <= 0 || a.nh % a.nkv != 0 || a.nh / a.nkv > 16) return false;
    const unsigned grid = (unsigned)(((a.n + 7) / 8) * a.nkv);
    hipLaunchKernelGGL(k_kolibri_sliding_wmma, dim3(grid), dim3(256), 0, st, a);
    return true;
}

bool launch_kolibri_sparse_score_wmma(const KolibriSparsePfArgs& a, hipStream_t st) {
    static const bool legacy = tona::env::flag("TONA_KOLIBRI_PF_LEGACY");
    if (legacy || a.nkv <= 0 || a.nh % a.nkv != 0) return false;
    const unsigned grid = (unsigned)((a.n + 7) / 8);
    hipLaunchKernelGGL(k_kolibri_sparse_score_wmma, dim3(grid), dim3(256), 0, st, a);
    return true;
}

bool launch_kolibri_sparse_attn_wmma(const KolibriSparsePfArgs& a, hipStream_t st) {
    static const bool legacy = tona::env::flag("TONA_KOLIBRI_PF_LEGACY");
    if (legacy || a.nkv <= 0 || a.nh % a.nkv != 0 || a.nh / a.nkv > 16) return false;
    const int64_t dense_lim = (int64_t)a.topk + kKolSink + kKolRecent;
    const int n_dense = (int)std::clamp<int64_t>(dense_lim - a.pos0, 0, a.n);
    if (n_dense > 0) {
        const unsigned grid = (unsigned)(((n_dense + 7) / 8) * a.nkv);
        hipLaunchKernelGGL(k_kolibri_sparse_dense_wmma, dim3(grid), dim3(256), 0, st, a, n_dense);
    }
    if (n_dense < a.n) {
        const unsigned grid = (unsigned)((((a.n - n_dense) + 7) / 8) * a.nkv);
        hipLaunchKernelGGL(k_kolibri_sparse_attn_wmma, dim3(grid), dim3(256), 0, st, a, n_dense);
    }
    return true;
}

}  // namespace tona::gpu
