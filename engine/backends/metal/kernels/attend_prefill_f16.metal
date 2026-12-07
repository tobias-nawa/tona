// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Shared FP16 BK=32 FlashAttention-2 helpers for Inkling 2 Mini (inkling_prefill.metal) and Kolibri 1.1
// (kolibri_prefill.metal):
//   - KV tiles staged in threadgroup half (BK = 32, 10.0-11.9 KB TG memory -> 2-3 TGs/core).
//   - Register-direct 4-lane softmax (lanes {l, l^1, l^8, l^9} share row mma_fm(l)) with fast::exp2.
//   - Accumulators acc[16] stay 100% pure simdgroup_float8x8 (no .thread_elements() on acc -> zero AGX register spill).
// Needs matvec_mma.metal (mma_fm, mma_fn).

template <uint COLS, uint BK, uint KV_STRIDE>
static inline void qk_tile_h(device const float* qh, uint q_row, uint valid_t, uint lane,
                             threadgroup const half* kv_col, thread simdgroup_float8x8 (&s)[BK / 8]) {
    constexpr uint BK8 = BK / 8;
    const uint fm = uint(mma_fm(ushort(lane))), fn = uint(mma_fn(ushort(lane)));
    const bool ok = fm < valid_t;
    device const float* qr = ok ? (qh + ulong(fm) * q_row) : qh;
    for (uint b = 0; b < BK8; ++b) s[b] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    for (uint k = 0; k < COLS; k += 8) {
        const float2 qv = ok ? *(device const float2*)(qr + k + fn) : float2(0.f);
        simdgroup_half8x8 qa;
        qa.thread_elements()[0] = half(qv.x);
        qa.thread_elements()[1] = half(qv.y);
        for (uint b = 0; b < BK8; ++b) {
            simdgroup_half8x8 kb;
            simdgroup_load(kb, kv_col + b * 8 * KV_STRIDE + k, KV_STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s[b], qa, kb, s[b]);
        }
    }
}

template <uint COLS8, uint BK8, uint KV_STRIDE>
static inline void pv_reg_h(bool rescale, threadgroup const float* dg, thread const simdgroup_half8x8 (&pm)[BK8],
                            threadgroup const half* kv_col, thread simdgroup_float8x8 (&acc)[COLS8]) {
    if (rescale) {
        simdgroup_float8x8 d;
        simdgroup_load(d, dg, 8);
        for (uint j = 0; j < COLS8; ++j) simdgroup_multiply(acc[j], d, acc[j]);
    }
    for (uint b = 0; b < BK8; ++b) {
        for (uint j = 0; j < COLS8; ++j) {
            simdgroup_half8x8 v;
            simdgroup_load(v, kv_col + b * 8 * KV_STRIDE + j * 8, KV_STRIDE);
            simdgroup_multiply_accumulate(acc[j], pm[b], v, acc[j]);
        }
    }
}

struct RegSmIn {
    uint c0, c_lo, pos, fm, fn;
    bool row_ok;
    float scale_log2e;
};

static inline float reg_sm_score(float raw, uint col, RegSmIn in) {
    return (in.row_ok && col >= in.c_lo && col <= in.pos) ? (raw * in.scale_log2e) : -INFINITY;
}

template <uint BK8>
static inline bool softmax_reg_dg(thread const simdgroup_float8x8 (&s)[BK8], RegSmIn in, threadgroup float* dg,
                                  thread float& m, thread float& l, thread simdgroup_half8x8 (&pm)[BK8]) {
    float mn = m, sc0[BK8], sc1[BK8];
    for (uint b = 0; b < BK8; ++b) {
        const uint ca = in.c0 + b * 8u + in.fn;
        sc0[b] = reg_sm_score(s[b].thread_elements()[0], ca, in);
        sc1[b] = reg_sm_score(s[b].thread_elements()[1], ca + 1u, in);
        mn = max(mn, max(sc0[b], sc1[b]));
    }
    mn = max(mn, simd_shuffle_xor(mn, 1));
    mn = max(mn, simd_shuffle_xor(mn, 8));
    const float f = (m == -INFINITY) ? 0.0f : fast::exp2(m - mn);
    const bool my_rescale = (m != -INFINITY) && (mn > m);
    float sum = 0.f;
    for (uint b = 0; b < BK8; ++b) {
        const float p0 = sc0[b] > -INFINITY ? fast::exp2(sc0[b] - mn) : 0.f;
        const float p1 = sc1[b] > -INFINITY ? fast::exp2(sc1[b] - mn) : 0.f;
        pm[b].thread_elements()[0] = half(p0);
        pm[b].thread_elements()[1] = half(p1);
        sum += p0 + p1;
    }
    sum += simd_shuffle_xor(sum, 1);
    sum += simd_shuffle_xor(sum, 8);
    m = mn;
    l = l * f + sum;
    if (in.fn == 0u) dg[in.fm * 9u] = f;
    return simd_any(my_rescale);
}

struct OutPlainAt {
    uint o_row, t0, valid_t, h, lane;
};

static inline void store_out_plain_128(device float* o, OutPlainAt at, threadgroup float* stage,
                                       threadgroup const float* l_row, thread simdgroup_float8x8 (&acc)[16]) {
    for (uint j = 0; j < 16u; ++j) {
        simdgroup_store(acc[j], stage, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = 0; e < 2u; ++e) {
            const uint idx = at.lane + 32u * e, tt = idx >> 3u, col = j * 8u + (idx & 7u);
            if (tt >= at.valid_t) continue;
            const float lv = l_row[tt];
            o[ulong(at.t0 + tt) * at.o_row + at.h * 128u + col] = lv > 0.f ? (stage[idx] / lv) : 0.f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}
