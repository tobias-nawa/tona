// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Decode attention of attend_group.metal on int8 planes (kernels/kv_q8.metal: per cell and KV head hd int8 values,
// then hd / 32 f32 scales, hd * 9 / 8 bytes). The simdgroups of a threadgroup are the Q heads of one KV head and read
// the same cells, so the threadgroup turns Q8_TILE cells into float(q) * scale in threadgroup memory once and every
// simdgroup reads them from there: converting in each simdgroup made the kernel ALU-bound, 2.1x the F16 time
// at 64K cells (research/measurements/2026-12-24-mac-ornith-kv8.md). A value is float(q) * scale either way, so the
// bits are those of the f32 kernel on the read-back values.

// 8 cells: 2 * 8 * 256 * 4 = 16 KB of threadgroup memory at head 256, half of the 32 KB of a threadgroup; 8 cells
// beat 4 and 12 in the 64K microbenchmark (same measurement file)
constant uint Q8_TILE = 8;

struct Q8Tile {
    threadgroup float* k;
    threadgroup float* v;
};

// Cells [t0, t0 + tn) of KV head kvh into the tile as float(q) * scale, all threads of the threadgroup
template <uint HD>
static inline void q8_stage(Q8Tile t, device const uchar* kc, device const uchar* vc, uint3 c_n_kvh, uint nkv,
                            uint2 tid_nt) {
    constexpr uint W = HD / 4, VEC = HD + HD / 8;
    const uint t0 = c_n_kvh.x, tn = c_n_kvh.y, kvh = c_n_kvh.z, tid = tid_nt.x, nt = tid_nt.y;
    for (uint i = tid; i < tn * W; i += nt) {
        const uint cell = i / W, w = i % W;
        device const uchar* kb = kc + (ulong(t0 + cell) * nkv + kvh) * VEC;
        device const uchar* vb = vc + (kb - kc);
        const float ks = ((device const float*)(kb + HD))[w / 8], vs = ((device const float*)(vb + HD))[w / 8];
        *(threadgroup float4*)(t.k + cell * HD + 4 * w) = float4(as_type<char4>(((device const uint*)kb)[w])) * ks;
        *(threadgroup float4*)(t.v + cell * HD + 4 * w) = float4(as_type<char4>(((device const uint*)vb)[w])) * vs;
    }
}

// The rows of attend_group.metal's lane layout, read from the tile that starts at cell t0
template <bool TWO>
struct TgKv {
    Q8Tile t;
    uint t0;
    static constant constexpr uint HD = TWO ? 256u : 128u;
    void row(threadgroup const float* x, uint c, uint lane, thread float4& x0, thread float4& x1) const {
        threadgroup const float4* f = (threadgroup const float4*)(x + (c - t0) * HD);
        x0 = f[lane];
        if (TWO) x1 = f[lane + 32];
    }
    void k(uint c, uint lane, thread float4& x0, thread float4& x1) const { row(t.k, c, lane, x0, x1); }
    void v(uint c, uint lane, thread float4& x0, thread float4& x1) const { row(t.v, c, lane, x0, x1); }
};

#define Q8_TILE_DECL(TWO)                                 \
    constexpr uint HD = TWO ? 256u : 128u;                \
    threadgroup float tk[Q8_TILE * HD], tv[Q8_TILE * HD]; \
    const Q8Tile tile { tk, tv }

// 512 threads: Bolt's 16 Q heads per KV head; without the bound the 4-token kernel compiled for 384 and its dispatch
// of 512 did nothing
template <bool G, bool TWO>
[[max_total_threads_per_threadgroup(512)]] kernel void attend_gpart_q8(
    device const float* q [[buffer(0)]], device const uchar* kc [[buffer(1)]], device const uchar* vc [[buffer(2)]],
    device float* part [[buffer(3)]], constant AttnGParams& P [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]], uint3 ntg [[threads_per_threadgroup]]) {
    Q8_TILE_DECL(TWO);
    const uint t = tg.z, kvh = tg.y, n = P.ncells + t, ps = attn_gpart_size(n), c0 = tg.x * ps;
    if (c0 >= n) return;
    const uint c1 = min(n, c0 + ps), h = kvh * (P.nh / P.nkv) + sg;
    const float qmul = P.scale * ATTN_LOG2E;
    device const float4* qh = (device const float4*)(q + t * P.qstride + h * (G ? 2 : 1) * P.hd);
    AttnTokAcc st[1] = {
        {qh[lane] * qmul, TWO ? qh[lane + 32] * qmul : float4(0.f), float4(0.f), float4(0.f), -INFINITY, 0.f}};
    for (uint t0 = c0; t0 < c1; t0 += Q8_TILE) {
        const uint ce = min(c1, t0 + Q8_TILE);
        q8_stage<HD>(tile, kc, vc, uint3(t0, ce - t0, kvh), P.nkv, uint2(tid, ntg.x));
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
    for (uint t0 = c0; t0 < c1_max; t0 += Q8_TILE) {
        const uint ce = min(c1_max, t0 + Q8_TILE);
        q8_stage<HD>(tile, kc, vc, uint3(t0, ce - t0, kvh), P.nkv, uint2(tid, ntg.x));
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
