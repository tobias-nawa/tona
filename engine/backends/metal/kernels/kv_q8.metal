// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The int8 K and V planes of the Ornith family on Metal: per (cell, KV head) hd int8 values, then hd / 32 f32 scales,
// hd * 9 / 8 bytes (the format attend_gpart*_q8 and attend_prefill_*_q8 read). K and V stay separate planes, so
// the state, the stash and the stored conversations keep their two planes per layer.
//   kvq8_commit   rows of the pass (float, after the norm and RoPE) into a plane at cells pos0 ..

static inline ulong kvq8_vec_bytes(uint hd) { return ulong(hd) + ulong(hd / 32u) * 4u; }

// One simdgroup per (token, KV head); lane l holds the values l + 32 g of group g, so one simd_max is one group's
// maximum: the rounding of kv8::quantize_vec (scale max|x| / 127, 1 for an all-zero group, nearest even)
kernel void kvq8_commit(device const float* src [[buffer(0)]], device uchar* plane [[buffer(1)]],
                        constant M3Kv8Params& P [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    const uint b = tg.x, kvh = tg.y;
    device const float* x = src + (ulong(b) * P.nkv + kvh) * P.hd;
    device uchar* v = plane + (ulong(P.pos0 + b) * P.nkv + kvh) * kvq8_vec_bytes(P.hd);
    device float* sc = (device float*)(v + P.hd);
    for (uint g = 0; g < P.hd / 32u; ++g) {
        const float a = x[g * 32u + lane];
        const float m = simd_max(fabs(a));
        const float scale = m > 0.0f ? m / 127.0f : 1.0f;
        ((device char*)v)[g * 32u + lane] = char(int(rint(precise::divide(a, scale))));
        if (lane == 0u) sc[g] = scale;
    }
}
