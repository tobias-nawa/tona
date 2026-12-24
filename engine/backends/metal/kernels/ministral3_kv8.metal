// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Ministral 3 with the int8 KV cache (models/kv_int8.h): per KV head K and V as int8, then one f32 scale per 32 values;
// one row per position and layer. Separate kernels, so the shared attention shaders (Bolt, Ornith, Granite, ...) stay
// as they are:
//   m3_kv8_commit      the pass's K and V (float, after RoPE) into the rows
//   m3_attend_gpart_kv8 decode attention over the rows, a tile at a time; the join is the shared attend_gjoin_plain
//   m3_kv8_to_f16      the cells [0, ncells) of a layer as F16 K and V, which the F16 prefill kernel reads
// The head size is 128 (a lane holds 4 dims, one float4), so the group of a lane is lane / 8.

static inline ulong m3_kv8_row_bytes(uint nkv, uint hd) {
    return ulong(nkv) * 2u * hd + ulong(nkv) * 2u * (hd / 32u) * 4u;
}

// One simdgroup per (token, KV head, K or V), one scale per 32 values (the simdgroup width): the rounding of
// kv8::quantize (nearest even, scale max|x| / 127). Same as inkling_kv_commit8.
kernel void m3_kv8_commit(device const float* k_buf [[buffer(0)]], device const float* v_buf [[buffer(1)]],
                          device uchar* kv [[buffer(2)]], constant M3Kv8Params& P [[buffer(3)]],
                          uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint b = tg.x, kvh = tg.y;
    const bool is_v = tg.z != 0u;
    device const float* src = (is_v ? v_buf : k_buf) + (ulong(b) * P.nkv + kvh) * P.hd;
    device uchar* row = kv + ulong(P.pos0 + b) * m3_kv8_row_bytes(P.nkv, P.hd);
    const ulong head = ulong(kvh) * 2u + (is_v ? 1u : 0u);
    device char* q = (device char*)(row + head * P.hd);
    device float* sc = (device float*)(row + ulong(P.nkv) * 2u * P.hd + head * (P.hd / 32u) * 4u);
    for (uint g = 0; g < P.hd / 32u; ++g) {
        const float x = src[g * 32u + lane];
        const float m = simd_max(fabs(x));
        const float scale = m > 0.0f ? m / 127.0f : 1.0f;
        q[g * 32u + lane] = char(int(rint(precise::divide(x, scale))));
        if (lane == 0u) sc[g] = scale;
    }
}

// Dims 4 * lane .. 4 * lane + 3 of K or V of one head at one cell, dequantized as q * scale in f32
struct M3Kv8Vec {
    uint nkv, hd, kvh;
    bool is_v;
};

static inline float4 m3_kv8_load4(device const uchar* kv, ulong cell, M3Kv8Vec v, uint lane) {
    device const uchar* row = kv + cell * m3_kv8_row_bytes(v.nkv, v.hd);
    const ulong head = ulong(v.kvh) * 2u + (v.is_v ? 1u : 0u);
    const float sc = ((device const float*)(row + ulong(v.nkv) * 2u * v.hd + head * (v.hd / 32u) * 4u))[lane / 8u];
    return float4(*(device const char4*)(row + head * v.hd + 4u * lane)) * sc;
}

// K and V of one KV head from the rows, for the tile of kv_tile.metal
struct M3Kv8Src {
    device const uchar* kv;
    uint nkv, hd, kvh;
    void kv4(uint cell, uint w, thread float4& k, thread float4& v) const {
        k = m3_kv8_load4(kv, ulong(cell), M3Kv8Vec{nkv, hd, kvh, false}, w);
        v = m3_kv8_load4(kv, ulong(cell), M3Kv8Vec{nkv, hd, kvh, true}, w);
    }
};

// Decode attention per (part, KV head, token of the pass), hd = 128, the 4-cell blocked lazy path of attend_gpart
// (attend_bk4 with B = 1) on a tile of cells at a time (kv_tile.metal): the Q heads of a KV head read the cells the
// threadgroup converted once, 28% less time at 64K cells than converting per simdgroup
// (research/measurements/2026-12-24-mac-kv-tile.md). Tiles start at c0 and hold a multiple of 4 cells, so the 4-cell
// blocks and the single tail steps, and the bits, are those of the kernel without the tile. Token t is tg.z, so any
// pass width gives the same bits per token.
kernel void m3_attend_gpart_kv8(device const float* q [[buffer(0)]], device const uchar* kv [[buffer(1)]],
                                device float* part [[buffer(2)]], constant AttnGParams& P [[buffer(3)]],
                                uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]],
                                uint3 ntg [[threads_per_threadgroup]]) {
    KV_TILE_DECL(128u);
    const uint t = tg.z, kvh = tg.y, n = P.ncells + t, ps = attn_gpart_size(n), c0 = tg.x * ps;
    if (c0 >= n) return;
    const uint c1 = min(n, c0 + ps), h = kvh * (P.nh / P.nkv) + sg;
    const float qmul = P.scale * ATTN_LOG2E;
    device const float4* qh = (device const float4*)(q + t * P.qstride + h * P.hd);
    AttnTokAcc st = {qh[lane] * qmul, float4(0.f), float4(0.f), float4(0.f), -INFINITY, 0.f};
    const M3Kv8Src src{kv, P.nkv, P.hd, kvh};
    for (uint t0 = c0; t0 < c1; t0 += KV_TILE) {
        const uint ce = min(c1, t0 + KV_TILE);
        kv_stage<128u>(tile, src, uint2(t0, ce - t0), uint2(tid, ntg.x));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint c = t0;
        for (; c + 3 < ce; c += 4) {
            float4 k4[4];
            for (uint k = 0; k < 4; ++k) k4[k] = kv_tile_row<128u>(tile.k, t0, c + k, lane);
            float sc[4];
            for (uint k = 0; k < 4; ++k) sc[k] = simd_sum(dot(st.q0, k4[k]));
            const float mb = max(max(sc[0], sc[1]), max(sc[2], sc[3]));
            if (mb > st.m) {
                const float corr = fast::exp2(st.m - mb);
                st.l *= corr;
                st.a0 *= corr;
                st.m = mb;
            }
            float p4[4];
            for (uint k = 0; k < 4; ++k) {
                p4[k] = fast::exp2(sc[k] - st.m);
                st.l += p4[k];
            }
            for (uint k = 0; k < 4; ++k) st.a0 += p4[k] * kv_tile_row<128u>(tile.v, t0, c + k, lane);
        }
        for (; c < ce; ++c) {
            const AttnKvVec cell = {kv_tile_row<128u>(tile.k, t0, c, lane), float4(0.f),
                                    kv_tile_row<128u>(tile.v, t0, c, lane), float4(0.f)};
            attend_step_lazy<false>(st, cell);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (st.m > -INFINITY) st.m *= ATTN_LN2;
    device float* out = part + ((ulong(t) * P.nh + h) * P.parts + tg.x) * (P.hd + 2);
    store_tok_acc_dyn<false>(out, st, P.hd, lane);
}

// The cells [0, P.n) of a layer as F16 K and V [cell][nkv][hd], four values per thread; the F16 prefill attention reads
// them. The clamp is the one of the F16 cache write (m3_clamp_f16).
kernel void m3_kv8_to_f16(device const uchar* kv [[buffer(0)]], device half* k16 [[buffer(1)]],
                          device half* v16 [[buffer(2)]], constant M3Kv8Params& P [[buffer(3)]],
                          uint idx [[thread_position_in_grid]]) {
    const uint per = P.nkv * (P.hd / 4u);
    if (ulong(idx) >= ulong(P.n) * per) return;
    const uint cell = idx / per, r = idx % per, head = r / (P.hd / 4u), lane = r % (P.hd / 4u);
    for (uint is_v = 0; is_v < 2u; ++is_v) {
        const float4 x = m3_kv8_load4(kv, ulong(cell), M3Kv8Vec{P.nkv, P.hd, head, is_v != 0u}, lane);
        device half* dst = (is_v ? v16 : k16) + (ulong(cell) * P.nkv + head) * P.hd + 4u * lane;
        dst[0] = m3_clamp_f16(x.x), dst[1] = m3_clamp_f16(x.y), dst[2] = m3_clamp_f16(x.z), dst[3] = m3_clamp_f16(x.w);
    }
}
