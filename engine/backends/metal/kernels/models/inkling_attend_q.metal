// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// inkling_attend_part on the quantized rows of the global visits (inkling_kv.metal), a tile of cells at a time
// (kv_tile.metal): the Q heads of a KV head read the K and V values the threadgroup converted once instead of each
// converting them. The cell order and every value are those of inkling_attend_part, so are the bits. Included by
// all.metal after inkling.metal.

// K and V of one KV head from the quantized rows, for the tile
struct InkKvqSrc {
    device const half* kv;
    constant InklingAttnParams* P;
    uint kvh;
    void kv4(uint cell, uint w, thread float4& k, thread float4& v) const {
        k = ink_kv8_load4(ink_kv8_vec(kv, *P, cell, kvh, false), w);
        v = ink_kv8_load4(ink_kv8_vec(kv, *P, cell, kvh, true), w);
    }
};

kernel void inkling_attend_part_q(device const float* q [[buffer(0)]], device const float* r [[buffer(1)]],
                                  device const float* sink [[buffer(2)]], device const float* rel_bias [[buffer(3)]],
                                  device const half* kv [[buffer(4)]], device float* part [[buffer(5)]],
                                  constant InklingAttnParams& P [[buffer(6)]],
                                  uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]],
                                  uint3 ntg [[threads_per_threadgroup]]) {
    KV_TILE_DECL(128u);
    const uint part_idx = tg.x, kvh = tg.y, b = tg.z, h = kvh * (P.nh / P.nkv) + sg;
    const uint pos = P.pos0 + b;
    const uint c0 = (P.local && pos + 1u > P.win) ? (pos + 1u - P.win) : 0u;
    const uint ps = ink_attn_part_size(pos - c0 + 1u), p0 = c0 + part_idx * ps;
    if (p0 > pos) return;
    const uint p1 = min(pos + 1u, p0 + ps);
    const float4 q0 = ((device const float4*)(q + (ulong(b) * P.nh + h) * 128u))[lane];
    const float rh = lane < P.rel ? r[(ulong(b) * P.nh + h) * P.rel + lane] : 0.0f;
    const float sink_h = sink[ulong(b) * P.nh + h];
    constexpr float LOG2E = 1.4426950408889634f;
    const InkKvqSrc src{kv, &P, kvh};
    float m = -INFINITY, l = 0.0f;
    float4 a0 = float4(0.0f);
    for (uint t0 = p0; t0 < p1; t0 += KV_TILE) {
        const uint te = min(p1, t0 + KV_TILE);
        kv_stage<128u>(tile, src, uint2(t0, te - t0), uint2(tid, ntg.x));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint p = t0; p < te; ++p) {
            const uint dist = pos - p;
            const float rb_v = (dist < P.extent && lane < P.rel) ? rel_bias[ulong(dist) * P.rel + lane] * rh : 0.0f;
            const float bias = simd_sum(rb_v);
            const float4 k = kv_tile_row<128u>(tile.k, t0, p, lane), v = kv_tile_row<128u>(tile.v, t0, p, lane);
            const float s = simd_sum(dot(q0, k)) * P.scale + (bias - sink_h);
            const float mn = max(m, s);
            const float corr = fast::exp2((m - mn) * LOG2E), w = fast::exp2((s - mn) * LOG2E);
            l = l * corr + w;
            a0 = a0 * corr + w * v;
            m = mn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float* out = part + ((ulong(b) * P.nh + h) * P.parts + part_idx) * 130u;
    for (uint j = 0; j < 4u; ++j) out[4u * lane + j] = a0[j];
    if (lane == 0u) out[128u] = m, out[129u] = l;
}
