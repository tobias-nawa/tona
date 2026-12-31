// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// FP16 BK=32 FlashAttention-2 sliding-window prefill for Kolibri 1.1 (HD = 128, BQ = 8, BK = 32,
// 10.5 KB TG memory -> 3 TGs/core, fast::exp2, pure simdgroup acc[16]).
// Needs attend_prefill_f16.metal and kolibri_attn.metal (KSlideTileIn).

static inline void k_slide_load_tile_h(device const half* ring, device const float* kv_buf,
                                       constant KolibriSlideParams& P, KSlideTileIn in, threadgroup half* dst) {
    constexpr uint KV_STRIDE = 136u;
    for (uint idx = in.tid; idx < 32u * 32u; idx += in.nt) {
        const uint r = idx >> 5u, col4 = idx & 31u, p = in.c0 + r;
        half4 v = half4(0.h);
        if (p <= in.last_pos) {
            if (p < P.pos0) {
                const ulong base = ulong(p % P.rcap) * 2u * P.nkv + (in.is_v ? P.nkv : 0u);
                v = ((device const half4*)(ring + (base + in.kvh) * 128u))[col4];
            } else {
                const ulong row = (ulong(p - P.pos0) * P.nkv + in.kvh) * 128u;
                v = half4(((device const float4*)(kv_buf + row))[col4]);
            }
        }
        *(threadgroup half4*)(dst + r * KV_STRIDE + col4 * 4u) = v;
    }
}

kernel void kolibri_sliding_prefill_f16(device const float* q [[buffer(0)]], device const half* ring [[buffer(1)]],
                                        device const float* k_buf [[buffer(2)]],
                                        device const float* v_buf [[buffer(3)]], device float* out [[buffer(4)]],
                                        constant KolibriSlideParams& P [[buffer(5)]],
                                        uint2 tg [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint HD = 128u, BK = 32u, BK8 = 4u, KV_STRIDE = 136u, HD8 = 16u;
    threadgroup half kv[BK * KV_STRIDE];
    threadgroup float dg[12u * 64u];
    threadgroup float l_tg[12u * 8u];

    const uint t0 = tg.x * 8u, valid_t = min(8u, P.nb - t0), kvh = tg.y, gqa = P.nh / P.nkv, nt = gqa * 32u;
    const uint h = kvh * gqa + sg, last_pos = P.pos0 + t0 + valid_t - 1u;
    const uint c_start = (P.pos0 + t0 + 1u > P.win) ? (P.pos0 + t0 + 1u - P.win) : 0u;
    const uint c_aligned = (c_start / BK) * BK;
    const float scale_log2e = P.scale * 1.4426950408889634f;
    const uint fm = uint(mma_fm(ushort(lane))), fn = uint(mma_fn(ushort(lane)));
    const bool row_ok = fm < valid_t;
    const uint pos = P.pos0 + t0 + fm;
    const uint c_lo = (pos + 1u > P.win) ? (pos + 1u - P.win) : 0u;

    threadgroup float* dg_sg = dg + sg * 64;
    dg_sg[lane] = 0.f;
    dg_sg[lane + 32] = 0.f;

    simdgroup_float8x8 acc[HD8];
    for (uint j = 0; j < HD8; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    device const float* qh = q + (ulong(t0) * P.nh + h) * HD;

    float m = -INFINITY, l = 0.f;
    for (uint c0 = c_aligned; c0 <= last_pos; c0 += BK) {
        k_slide_load_tile_h(ring, k_buf, P, KSlideTileIn{c0, last_pos, kvh, tid, nt, false}, kv);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 s[BK8];
        qk_tile_h<HD, BK, KV_STRIDE>(qh, P.nh * HD, valid_t, lane, kv, s);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        k_slide_load_tile_h(ring, v_buf, P, KSlideTileIn{c0, last_pos, kvh, tid, nt, true}, kv);
        simdgroup_half8x8 pm[BK8];
        const bool any_rescale =
            softmax_reg_dg<BK8>(s, RegSmIn{c0, c_lo, pos, fm, fn, row_ok, scale_log2e}, dg_sg, m, l, pm);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        pv_reg_h<HD8, BK8, KV_STRIDE>(any_rescale, dg_sg, pm, kv, acc);
        if (c0 + BK <= last_pos) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (fn == 0u) l_tg[sg * 8 + fm] = l;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    store_out_plain_128(out, OutPlainAt{P.nh * HD, t0, valid_t, h, lane}, dg_sg, l_tg + sg * 8, acc);
}
