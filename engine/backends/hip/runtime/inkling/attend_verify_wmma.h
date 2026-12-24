// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Multi-token split-K WMMA verify attention for Inkling-2-Mini (2 <= tokens <= 8): 5 tokens x 3 GQA heads = 15 rows
// fit in a single 16-row WMMA tile, so all verify tokens share one KV read per KV head (4-5x less KV HBM traffic than
// k_attend_gqa_split). Uses Ccb = 32 (18.5 KB LDS -> 3 blocks/WGP) with 2 waves/block and merges partials in LDS before
// writing the scratch format consumed by k_attend_gqa_reduce. Included by attend_tile.hip.
#pragma once

namespace tona::gpu::inkling {
namespace {

constexpr int kVerifyCcb = 32;
constexpr int kVerifyWaves = 2;
constexpr int kVerifyToks = 5;

template <int CCB, int THREADS, tona::kv8::RowFormat F>
__device__ __forceinline__ void stage_inkling_kv_ccb(const AttendRel& a, int kvh, int64_t k_hi, _Float16* Ks,
                                                     _Float16* Vt, int64_t c0) {
    using Geo = tona::gpu::fw::Geo<kD, CCB>;
    constexpr int GROUPS = kD / 8, ITEMS = CCB * GROUPS;
#pragma unroll
    for (int i = 0; i < ITEMS / THREADS; i++) {
        const int it = (int)threadIdx.x + i * THREADS;
        const int cc = it % CCB, gq = it / CCB;
        const int64_t pk = c0 + cc;
        tona::gpu::fa::half8 kh8 = {}, vh8 = {};
        if (pk <= k_hi) {
            if (a.kv8) {
                const uint8_t* r8 = kv8_row_f<F>(a, pk);
                kh8 = kv8_load8_f16_f<F>(r8, a, kvh, false, gq * 8);
                vh8 = kv8_load8_f16_f<F>(r8, a, kvh, true, gq * 8);
            } else {
                const int64_t cell = a.ring ? pk % a.ring : pk;
                const int64_t at = (cell * a.nkv + kvh) * kD + gq * 8;
                kh8 = *reinterpret_cast<const tona::gpu::fa::half8*>(a.K + at);
                vh8 = *reinterpret_cast<const tona::gpu::fa::half8*>(a.V + at);
            }
        }
        *reinterpret_cast<tona::gpu::fa::half8*>(&Ks[cc * Geo::LQ + gq * 8]) = kh8;
#pragma unroll
        for (int j = 0; j < 8; j++) Vt[(gq * 8 + j) * Geo::VS + cc] = vh8[j];
    }
}

template <int CCB, bool kOzaki>
__device__ __forceinline__ tona::gpu::fa::float8 scores_ccb(const InkQPair& qp, const _Float16* Ks, int sub, int lane) {
    using Geo = tona::gpu::fw::Geo<kD, CCB>;
    const int r16 = lane & 15, kh = (lane >> 4) * 8;
    tona::gpu::fa::float8 sv_hi = {}, sv_lo = {};
#pragma unroll
    for (int i = 0; i < kD / 16; i++) {
#ifdef TONA_HIP_RDNA3
        (void)kh;
        const tona::gpu::wmma_half16 kb =
            *reinterpret_cast<const tona::gpu::wmma_half16*>(&Ks[(sub * 16 + r16) * Geo::LQ + 16 * i]);
        sv_hi = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kb, qp.hi[i], sv_hi);
        if constexpr (kOzaki) sv_lo = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kb, qp.lo[i], sv_lo);
#else
        const tona::gpu::fa::half8 kb =
            *reinterpret_cast<const tona::gpu::fa::half8*>(&Ks[(sub * 16 + r16) * Geo::LQ + 16 * i + kh]);
        sv_hi = tona::gpu::wmma_f16_w32(kb, qp.hi[i], sv_hi);
        if constexpr (kOzaki) sv_lo = tona::gpu::wmma_f16_w32(kb, qp.lo[i], sv_lo);
#endif
    }
    tona::gpu::fa::float8 out;
#pragma unroll
    for (int e = 0; e < 8; e++) out[e] = kOzaki ? (sv_hi[e] + sv_lo[e]) : sv_hi[e];
#ifdef TONA_HIP_RDNA3
    return tona::gpu::wmma_acc_11_to_12(out);
#else
    return out;
#endif
}

__device__ __forceinline__ float verify_rel_score(float v, const AttendRel& a, const InkRowCtx& rc, int64_t pk,
                                                  int64_t je) {
    if (!rc.row_ok || pk >= je || pk > rc.row_pos || pk < rc.row_lo) return -INFINITY;
    const int64_t dist = rc.row_pos - pk;
    float bias = 0.0f;
    if (dist < a.extent) {
        const float4* const rb4 = reinterpret_cast<const float4*>(a.rel_bias + dist * kRel);
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const float4 b = rb4[q], r = rc.r4[q];
            bias += b.x * r.x + b.y * r.y + b.z * r.z + b.w * r.w;
        }
    }
    return v + bias - rc.sink;
}

template <bool kOzaki>
__device__ __forceinline__ InkProbPair verify_softmax_step(tona::gpu::fa::float8 v, const AttendRel& a,
                                                           const InkRowCtx& rc, int64_t cb, int64_t je,
                                                           tona::gpu::fw::State<kD>& s) {
    const int kh = ((int)threadIdx.x & 16) >> 1;
    float mx = -INFINITY;
#pragma unroll
    for (int e = 0; e < 8; e++) {
        v[e] = verify_rel_score(v[e], a, rc, cb + kh + e, je);
        mx = fmaxf(mx, v[e]);
    }
    const float new_m = fmaxf(s.m, fmaxf(mx, tona::gpu::fw::xor16(mx)));
    const bool any = new_m > -INFINITY;
    tona::gpu::fa::float8 p;
#pragma unroll
    for (int e = 0; e < 8; e++) p[e] = (any && v[e] > -INFINITY) ? expf(v[e] - new_m) : 0.0f;
    tona::gpu::fa::float8 t, u, w;
#pragma unroll
    for (int e = 0; e < 8; e++) t[e] = p[e] + tona::gpu::fw::xor16(p[e]);
#pragma unroll
    for (int e = 0; e < 8; e++) u[e] = t[e] + t[e ^ 4];
#pragma unroll
    for (int e = 0; e < 8; e++) w[e] = u[e] + u[e ^ 2];
    InkProbPair out{};
    out.al = (any && s.m > -INFINITY) ? expf(s.m - new_m) : 0.0f;
    s.m = new_m, s.l = s.l * out.al + (w[0] + w[1]);
#pragma unroll
    for (int e = 0; e < 8; e++) {
        const _Float16 hi = (_Float16)p[e];
        out.hi[e] = hi;
        if constexpr (kOzaki) out.lo[e] = (_Float16)(p[e] - (float)hi);
    }
    return out;
}

template <int CCB, bool kOzaki>
__device__ __forceinline__ void accumulate_ccb(tona::gpu::fw::State<kD>& s, const _Float16* Vt, int sub,
                                               const InkProbPair& pp, int lane) {
    tona::gpu::fw::accumulate<kD, CCB>(s, Vt, sub, pp.hi, pp.al, lane);
    if constexpr (kOzaki) tona::gpu::fw::accumulate<kD, CCB>(s, Vt, sub, pp.lo, 1.0f, lane);
}

union VerifySm {
    _Float16 kv[tona::gpu::fw::Geo<kD, kVerifyCcb>::BYTES / 2];
    float red[kVerifyWaves][kVerifyToks * kGroup][kD + 2];
};

__device__ __forceinline__ void verify_merge_waves(const AttendRel& a, const VerifySm& sm, int splits, int n_rows) {
    const int kvh = (int)blockIdx.x, sp = (int)blockIdx.y, t0 = (int)blockIdx.z * kVerifyToks;
    const int tid = (int)threadIdx.x;
    for (int r = 0; r < n_rows; r++) {
        const float m0 = sm.red[0][r][0], l0 = sm.red[0][r][1];
        const float m1 = sm.red[1][r][0], l1 = sm.red[1][r][1];
        const float mx = fmaxf(m0, m1);
        const float c0 = (mx > -INFINITY && l0 > 0.0f) ? expf(m0 - mx) : 0.0f;
        const float c1 = (mx > -INFINITY && l1 > 0.0f) ? expf(m1 - mx) : 0.0f;
        const int rtok = t0 + r / kGroup, rh = kvh * kGroup + r % kGroup;
        float* const dst = a.scratch + (((int64_t)rtok * a.nh + rh) * splits + sp) * (kD + 2);
        if (tid == 0) dst[0] = mx, dst[1] = l0 * c0 + l1 * c1;
        dst[2 + tid] = sm.red[0][r][2 + tid] * c0 + sm.red[1][r][2 + tid] * c1;
        dst[2 + tid + 64] = sm.red[0][r][2 + tid + 64] * c0 + sm.red[1][r][2 + tid + 64] * c1;
    }
}

template <bool kOzaki, tona::kv8::RowFormat F>
__global__ void __launch_bounds__(kVerifyWaves * 32) k_attend_wmma_split(AttendRel a, int splits) {
    using Geo = tona::gpu::fw::Geo<kD, kVerifyCcb>;
    __shared__ __attribute__((aligned(16))) VerifySm sm;
    const int kvh = (int)blockIdx.x, sp = (int)blockIdx.y, t0 = (int)blockIdx.z * kVerifyToks;
    const int ntok = min(kVerifyToks, a.tokens - t0), n_rows = ntok * kGroup;
    const int tid = (int)threadIdx.x, lane = tid & 31, wave = tid >> 5, r16 = lane & 15, kh = (lane >> 4) * 8;
    const int64_t base = a.pos_dev ? *a.pos_dev : a.pos0;
    const int64_t blk_lo = a.window ? max(base + t0 - a.window + 1, (int64_t)0) : 0;
    const int64_t blk_hi = base + t0 + ntok - 1;
    const int64_t per = (blk_hi - blk_lo + 1 + splits - 1) / splits;
    const int64_t jb = blk_lo + (int64_t)sp * per, je = min(blk_hi + 1, jb + per);
    if (jb >= je) {
        if (tid < n_rows) {
            const int tok = t0 + tid / kGroup, h = kvh * kGroup + tid % kGroup;
            float* const dst = a.scratch + (((int64_t)tok * a.nh + h) * splits + sp) * (kD + 2);
            dst[0] = -INFINITY, dst[1] = 0.0f;
        }
        return;
    }
    const int tok = t0 + r16 / kGroup, h = kvh * kGroup + r16 % kGroup;
    const InkRowCtx rc = load_ink_row_ctx(a, tok, h, r16, base);
    InkQPair qp{};
    const float* const qr = rc.row_ok ? a.q + ((int64_t)tok * a.nh + h) * kD : nullptr;
    load_q_pair(qp, qr, rsqrtf((float)kD), lane);
    tona::gpu::fw::State<kD> s{};
    s.m = -INFINITY, s.l = 0.0f;

    _Float16* const Ks = sm.kv;
    _Float16* const Vt = sm.kv + kVerifyCcb * Geo::LQ;
    for (int64_t c0 = jb; c0 < je; c0 += kVerifyCcb) {
        __syncthreads();
        stage_inkling_kv_ccb<kVerifyCcb, kVerifyWaves * 32, F>(a, kvh, je - 1, Ks, Vt, c0);
        __syncthreads();
        const int64_t cb = c0 + wave * 16;
        if (cb < je) {
            const InkProbPair pp =
                verify_softmax_step<kOzaki>(scores_ccb<kVerifyCcb, kOzaki>(qp, Ks, wave, lane), a, rc, cb, je, s);
            accumulate_ccb<kVerifyCcb, kOzaki>(s, Vt, wave, pp, lane);
        }
    }
    __syncthreads();
    if (rc.row_ok) {
        if (kh == 0) sm.red[wave][r16][0] = s.m, sm.red[wave][r16][1] = s.l;
#pragma unroll
        for (int d = 0; d < kD / 16; d++)
#pragma unroll
            for (int e = 0; e < 8; e++) sm.red[wave][r16][2 + 16 * d + tona::gpu::wmma_row(kh, e)] = s.acc[d][e];
    }
    __syncthreads();
    verify_merge_waves(a, sm, splits, n_rows);
}

}  // namespace
}  // namespace tona::gpu::inkling
