// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Decode attention of attend_group.metal on int8 planes (kernels/kv_q8.metal: per cell and KV head hd int8 values,
// then hd / 32 f32 scales, hd * 9 / 8 bytes), a tile of cells at a time (kv_tile.metal), so the blocked softmax of the
// F16 kernel runs on values converted once per threadgroup.

// K and V of KV head kvh in the int8 planes: per cell and KV head HD values, then HD / 32 f32 scales
template <uint HD>
struct Q8PlaneSrc {
    device const uchar* kc;
    device const uchar* vc;
    uint nkv, kvh;
    void kv4(uint cell, uint w, thread float4& k, thread float4& v) const {
        constexpr uint VEC = HD + HD / 8;
        device const uchar* kb = kc + (ulong(cell) * nkv + kvh) * VEC;
        device const uchar* vb = vc + (kb - kc);
        const float ks = ((device const float*)(kb + HD))[w / 8], vs = ((device const float*)(vb + HD))[w / 8];
        k = float4(as_type<char4>(((device const uint*)kb)[w])) * ks;
        v = float4(as_type<char4>(((device const uint*)vb)[w])) * vs;
    }
};

// The rows of attend_group.metal's lane layout, read from the tile that starts at cell t0
template <bool TWO>
struct TgKv {
    KvTile t;
    uint t0;
    static constant constexpr uint HD = TWO ? 256u : 128u;
    void k(uint c, uint lane, thread float4& x0, thread float4& x1) const {
        x0 = kv_tile_row<HD>(t.k, t0, c, lane);
        if (TWO) x1 = kv_tile_row<HD>(t.k, t0, c, lane, 1);
    }
    void v(uint c, uint lane, thread float4& x0, thread float4& x1) const {
        x0 = kv_tile_row<HD>(t.v, t0, c, lane);
        if (TWO) x1 = kv_tile_row<HD>(t.v, t0, c, lane, 1);
    }
};

#define Q8_TILE_DECL(TWO)                  \
    constexpr uint HD = TWO ? 256u : 128u; \
    KV_TILE_DECL(HD)

// 512 threads: Bolt's 16 Q heads per KV head; without the bound the 4-token kernel compiled for 384 and its dispatch
// of 512 did nothing
template <bool G, bool TWO>
[[max_total_threads_per_threadgroup(512)]] kernel void attend_gpart_q8(
    device const float* q [[buffer(0)]], device const uchar* kc [[buffer(1)]], device const uchar* vc [[buffer(2)]],
    device float* part [[buffer(3)]], constant AttnGParams& P [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]], uint3 ntg [[threads_per_threadgroup]]) {
    Q8_TILE_DECL(TWO);
    const Q8PlaneSrc<HD> src{kc, vc, P.nkv, tg.y};
    const uint t = tg.z, kvh = tg.y, n = P.ncells + t, ps = attn_gpart_size(n), c0 = tg.x * ps;
    if (c0 >= n) return;
    const uint c1 = min(n, c0 + ps), h = kvh * (P.nh / P.nkv) + sg;
    const float qmul = P.scale * ATTN_LOG2E;
    device const float4* qh = (device const float4*)(q + t * P.qstride + h * (G ? 2 : 1) * P.hd);
    AttnTokAcc st[1] = {
        {qh[lane] * qmul, TWO ? qh[lane + 32] * qmul : float4(0.f), float4(0.f), float4(0.f), -INFINITY, 0.f}};
    for (uint t0 = c0; t0 < c1; t0 += KV_TILE) {
        const uint ce = min(c1, t0 + KV_TILE);
        kv_stage<HD>(tile, src, uint2(t0, ce - t0), uint2(tid, ntg.x));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const TgKv<TWO> kv{tile, t0};
        uint c = t0;
        for (; c + 3 < ce; c += 4) attend_bk4<1, TWO>(st, kv, c, lane);
        for (; c < ce; ++c) attend_step_lazy<TWO>(st[0], load_kv_dyn(kv, c, lane));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (st[0].m > -INFINITY) st[0].m *= ATTN_LN2;
    device float* out = part + ((ulong(t) * P.nh + h) * P.parts + tg.x) * (P.hd + 2);
    store_tok_acc_dyn<TWO>(out, st[0], P.hd, lane);
}

// The B-token form of attend_gpart_m: the same 4-cell steps, a tile at a time
template <bool G, bool TWO, int B>
[[max_total_threads_per_threadgroup(512)]] kernel void attend_gpart_q8_m(
    device const float* q [[buffer(0)]], device const uchar* kc [[buffer(1)]], device const uchar* vc [[buffer(2)]],
    device float* part [[buffer(3)]], constant AttnGParams& P [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]], uint3 ntg [[threads_per_threadgroup]]) {
    Q8_TILE_DECL(TWO);
    const Q8PlaneSrc<HD> src{kc, vc, P.nkv, tg.y};
    const uint kvh = tg.y, n0 = P.ncells, n_max = n0 + uint(B - 1);
    const uint ps = attn_gpart_size(n0), c0 = tg.x * ps;
    if (c0 >= n_max) return;
    const uint c1_max = min(n_max, c0 + ps), c1_all = max(c0, min(n0, c1_max)), h = kvh * (P.nh / P.nkv) + sg;
    const float qmul = P.scale * ATTN_LOG2E;
    AttnTokAcc st[B];
    for (int b = 0; b < B; ++b) {
        device const float4* qh = (device const float4*)(q + ulong(b) * P.qstride + h * (G ? 2 : 1) * P.hd);
        st[b] = {qh[lane] * qmul, TWO ? qh[lane + 32] * qmul : float4(0.f), float4(0.f), float4(0.f), -INFINITY, 0.f};
    }
    for (uint t0 = c0; t0 < c1_max; t0 += KV_TILE) {
        const uint ce = min(c1_max, t0 + KV_TILE);
        kv_stage<HD>(tile, src, uint2(t0, ce - t0), uint2(tid, ntg.x));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const TgKv<TWO> kv{tile, t0};
        for (uint c = t0; c < ce; c += 4) {
            if (c + 3 < c1_all)
                attend_bk4<B, TWO>(st, kv, c, lane);
            else
                attend_tail_bk4<B, TWO>(st, kv, uint3(c, n0, c1_max), lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int b = 0; b < B; ++b) {
        if (c0 >= n0 + uint(b)) continue;
        if (st[b].m > -INFINITY) st[b].m *= ATTN_LN2;
        device float* out = part + ((ulong(b) * P.nh + h) * P.parts + tg.x) * (P.hd + 2);
        store_tok_acc_dyn<TWO>(out, st[b], P.hd, lane);
    }
}

// clang-format off
#define ATTEND_Q8_ARGS device const float*, device const uchar*, device const uchar*, device float*, \
    constant AttnGParams&, uint3, uint, uint, uint, uint3
template [[host_name("attend_gpart_q8")]] kernel void attend_gpart_q8<true, true>(ATTEND_Q8_ARGS);
template [[host_name("attend_gpart_plain_q8")]] kernel void attend_gpart_q8<false, false>(ATTEND_Q8_ARGS);
template [[host_name("attend_gpart_q8_m2")]] kernel void attend_gpart_q8_m<true, true, 2>(ATTEND_Q8_ARGS);
template [[host_name("attend_gpart_plain_q8_m2")]] kernel void attend_gpart_q8_m<false, false, 2>(ATTEND_Q8_ARGS);
template [[host_name("attend_gpart_plain_q8_m3")]] kernel void attend_gpart_q8_m<false, false, 3>(ATTEND_Q8_ARGS);
template [[host_name("attend_gpart_plain_q8_m4")]] kernel void attend_gpart_q8_m<false, false, 4>(ATTEND_Q8_ARGS);
// clang-format on
