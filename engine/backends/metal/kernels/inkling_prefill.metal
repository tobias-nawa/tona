// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Tiled FP16 FlashAttention-2 prefill for Inkling 2 Mini (HD = 128, BQ = 16, BK = 32, H = 3 ->
// 6 simdgroups / 192 threads, 10.0 KB TG memory -> 3 TGs/core, pure simdgroup acc[16]).
// Supports relative-position bias + sink key (m=0, l=1).
// Needs attend_prefill_f16.metal (qk_tile_h, pv_reg_h, store_out_plain_128).

struct InkTileIn {
    uint c0, last_pos, kvh, tid;
    bool is_v;
};

static inline void ink_load_kv_tile_h(device const half* kv_ring, device const float* kv_buf,
                                      constant InklingAttnParams& P, InkTileIn in, threadgroup half* dst) {
    constexpr uint HD4 = 32u, KV_STRIDE = 136u;
    for (uint idx = in.tid; idx < 32u * HD4; idx += 192u) {
        const uint r = idx >> 5u, col4 = idx & 31u, p = in.c0 + r;
        half4 v = half4(0.h);
        if (p <= in.last_pos) {
            if (P.kv8 != 0u) {
                const InkKv8Vec e = ink_kv8_vec(kv_ring, P, p, in.kvh, in.is_v);
                v = half4(float4(((device const char4*)e.q)[col4]) * e.s[col4 >> 3u]);
            } else if (p < P.pos0) {
                const ulong slot = P.local ? ulong(p % P.rcap) : ulong(p);
                const ulong base = slot * 2u * P.nkv + (in.is_v ? P.nkv : 0u);
                v = ((device const half4*)(kv_ring + (base + in.kvh) * 128u))[col4];
            } else {
                const ulong row = (ulong(p - P.pos0) * P.nkv + in.kvh) * 128u;
                v = half4(((device const float4*)(kv_buf + row))[col4]);
            }
        }
        *(threadgroup half4*)(dst + r * KV_STRIDE + col4 * 4u) = v;
    }
}

static inline float ink_rel_bias_at(device const float* rel_bias, device const float* r_row, uint dist, uint rel,
                                    uint extent) {
    if (dist >= extent) return 0.f;
    float s = 0.f;
    device const float* rb = rel_bias + ulong(dist) * rel;
    for (uint u = 0; u < rel; ++u) s += rb[u] * r_row[u];
    return s;
}

struct InkSmCtx {
    device const float* rel_bias;
    device const float* r_row;
    uint c0, c_lo, pos, fm, fn, rel, extent;
    bool row_ok;
    float scale, sink_h;
};

static inline uint ink_c_lo(uint p, constant InklingAttnParams& P) {
    return (P.local && p + 1u > P.win) ? (p + 1u - P.win) : 0u;
}

static inline float ink_score_at(float raw, uint col, InkSmCtx ctx) {
    constexpr float LOG2E = 1.4426950408889634f;
    if (!ctx.row_ok || col < ctx.c_lo || col > ctx.pos) return -INFINITY;
    const float rb = ink_rel_bias_at(ctx.rel_bias, ctx.r_row, ctx.pos - col, ctx.rel, ctx.extent);
    return (raw * ctx.scale + (rb - ctx.sink_h)) * LOG2E;
}

static inline bool ink_softmax_tile(thread const simdgroup_float8x8 (&s)[4], InkSmCtx ctx, threadgroup float* dg_sg,
                                    thread float& m, thread float& l, thread simdgroup_half8x8 (&pm)[4]) {
    float mn = m, sc0[4], sc1[4];
    for (uint b = 0; b < 4u; ++b) {
        const uint ca = ctx.c0 + b * 8u + ctx.fn;
        sc0[b] = ink_score_at(s[b].thread_elements()[0], ca, ctx);
        sc1[b] = ink_score_at(s[b].thread_elements()[1], ca + 1u, ctx);
        mn = max(mn, max(sc0[b], sc1[b]));
    }
    mn = max(mn, simd_shuffle_xor(mn, 1));
    mn = max(mn, simd_shuffle_xor(mn, 8));
    const float f = fast::exp2(m - mn);
    const bool any_rescale = simd_any(mn > m);
    if (ctx.fn == 0u) dg_sg[ctx.fm * 9u] = f;
    float sum = 0.f;
    for (uint b = 0; b < 4u; ++b) {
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
    return any_rescale;
}

kernel void inkling_attend_prefill_128(device const float* q [[buffer(0)]], device const float* r [[buffer(1)]],
                                       device const float* sink [[buffer(2)]],
                                       device const float* rel_bias [[buffer(3)]], device const half* kv [[buffer(4)]],
                                       device const float* k_buf [[buffer(5)]], device const float* v_buf [[buffer(6)]],
                                       device float* o [[buffer(7)]], constant InklingAttnParams& P [[buffer(8)]],
                                       uint2 tg [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint H = 3u, HD = 128u, BK = 32u, BK8 = 4u, KV_STRIDE = 136u, HD8 = 16u;
    threadgroup half kv_tg[BK * KV_STRIDE];
    threadgroup float dg[6 * 64];
    threadgroup float l_tg[6 * 8];

    const uint t_tg = tg.x * 16u, valid_tg = min(16u, P.nb - t_tg);
    const uint t0 = t_tg + (sg / H) * 8u, valid_t = t0 < P.nb ? min(8u, P.nb - t0) : 0u;
    const uint kvh = tg.y, group = P.nh / P.nkv, hh = sg % H;
    const bool active = (hh < group) && (valid_t > 0u);
    const uint h = kvh * group + hh, last_pos = P.pos0 + t_tg + valid_tg - 1u;
    const uint c_aligned = (ink_c_lo(P.pos0 + t_tg, P) / BK) * BK;
    const uint fm = uint(mma_fm(ushort(lane))), fn = uint(mma_fn(ushort(lane)));
    const bool row_ok = active && (fm < valid_t);
    const uint pos = P.pos0 + t0 + fm;
    const uint c_lo = ink_c_lo(pos, P);

    threadgroup float* dg_sg = dg + sg * 64;
    dg_sg[lane] = 0.f;
    dg_sg[lane + 32] = 0.f;

    simdgroup_float8x8 acc[HD8];
    for (uint j = 0; j < HD8; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    const uint q_row = P.nh * HD;
    device const float* qh = q + ulong(t0) * q_row + h * HD;
    device const float* r_row = row_ok ? (r + (ulong(t0 + fm) * P.nh + h) * P.rel) : r;
    const float sink_h = row_ok ? sink[ulong(t0 + fm) * P.nh + h] : 0.f;
    float m = 0.0f, l = 1.0f;  // sink key at score 0 (m = 0, l = 1, v = 0)

    for (uint c0 = c_aligned; c0 <= last_pos; c0 += BK) {
        ink_load_kv_tile_h(kv, k_buf, P, InkTileIn{c0, last_pos, kvh, tid, false}, kv_tg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 s[BK8];
        if (active) qk_tile_h<HD, BK, KV_STRIDE>(qh, q_row, valid_t, lane, kv_tg, s);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ink_load_kv_tile_h(kv, v_buf, P, InkTileIn{c0, last_pos, kvh, tid, true}, kv_tg);
        simdgroup_half8x8 pm[BK8];
        bool any_rescale = false;
        if (active) {
            const InkSmCtx ctx{rel_bias, r_row, c0, c_lo, pos, fm, fn, P.rel, P.extent, row_ok, P.scale, sink_h};
            any_rescale = ink_softmax_tile(s, ctx, dg_sg, m, l, pm);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) pv_reg_h<HD8, BK8, KV_STRIDE>(any_rescale, dg_sg, pm, kv_tg, acc);
        if (c0 + BK <= last_pos) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!active) return;
    if (fn == 0u) l_tg[sg * 8 + fm] = l;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    store_out_plain_128(o, OutPlainAt{q_row, t0, valid_t, h, lane}, dg_sg, l_tg + sg * 8, acc);
}
