// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Inkling's quantized KV rows (models/kv_int8.h) on Metal: the reads of int8 and int4 values and the commit kernel.
// Included by inkling.metal after InklingAttnParams.

// The quantized rows of the global visits (models/kv_int8.h): per KV head K then V with P.kv_bits per value (int8, or
// two values per byte with the even index in the low nibble), then the f32 scales (hd / 32 per vector). The buffer is
// read as bytes; every position of the pass is committed before the attention runs.
struct InkKv8Vec {
    device const uchar* q;
    device const float* s;
    uint bits;
};

static inline ulong ink_kv8_vec_bytes(constant InklingAttnParams& P) { return ulong(P.hd) * P.kv_bits / 8u; }

static inline ulong ink_kv8_row(constant InklingAttnParams& P, uint p) {
    return ulong(p) * (ulong(P.nkv) * 2u * ink_kv8_vec_bytes(P) + ulong(P.nkv) * 2u * (P.hd / 32u) * 4u);
}

static inline InkKv8Vec ink_kv8_vec(device const half* kv, constant InklingAttnParams& P, uint p, uint kvh, bool is_v) {
    device const uchar* row = (device const uchar*)kv + ink_kv8_row(P, p);
    const ulong head = ulong(kvh) * 2u + (is_v ? 1u : 0u), vb = ink_kv8_vec_bytes(P);
    return {row + head * vb, (device const float*)(row + ulong(P.nkv) * 2u * vb + head * (P.hd / 32u) * 4u), P.kv_bits};
}

// Values 4 * i4 .. 4 * i4 + 3 of a vector, scaled. extract_bits of a signed int sets the upper bits to the field's top
// bit (Metal Shading Language Specification 4.1, 6.4 Integer Functions), so a nibble reads back as -8..7 like
// kv8::nibble_of on the host.
static inline float4 ink_kv8_load4(InkKv8Vec e, uint i4) {
    const float s = e.s[i4 >> 3u];
    if (e.bits == 8u) return float4(((device const char4*)e.q)[i4]) * s;
    const int w = int(((device const ushort*)e.q)[i4]);
    return float4(extract_bits(w, 0u, 4u), extract_bits(w, 4u, 4u), extract_bits(w, 8u, 4u), extract_bits(w, 12u, 4u)) *
           s;
}

// Value d of a vector, scaled
static inline float ink_kv8_value(InkKv8Vec e, uint d) {
    const int q = e.bits == 8u ? int(((device const char*)e.q)[d]) : extract_bits(int(e.q[d >> 1u]), (d & 1u) * 4u, 4u);
    return float(q) * e.s[d >> 5u];
}

// Commit K and V of [pos0, pos0 + nb) to the quantized cache of a global visit: one simdgroup per (token, KV head, K or
// V), one scale per 32 values (the simdgroup width), the rounding of kv8::quantize (nearest even, scale max|x| /
// levels, 127 for 8 bit, 7 for 4 bit). In 4 bit the even lane reads value lane + 1 from the source itself and writes
// the whole byte (kv8::pack_pair), so no two lanes write into one byte and no lane order is assumed for the pairing.
kernel void inkling_kv_commit8(device const float* k_buf [[buffer(0)]], device const float* v_buf [[buffer(1)]],
                               device uchar* kv [[buffer(2)]], constant InklingAttnParams& P [[buffer(3)]],
                               uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint b = tg.x, kvh = tg.y;
    const bool is_v = tg.z != 0u;
    device const float* src = (is_v ? v_buf : k_buf) + (ulong(b) * P.nkv + kvh) * P.hd;
    device uchar* row = kv + ink_kv8_row(P, P.pos0 + b);
    const ulong head = ulong(kvh) * 2u + (is_v ? 1u : 0u);
    const ulong vb = ink_kv8_vec_bytes(P);
    device uchar* q = row + head * vb;
    device float* sc = (device float*)(row + ulong(P.nkv) * 2u * vb + head * (P.hd / 32u) * 4u);
    const bool b4 = P.kv_bits == 4u;
    for (uint g = 0; g < P.hd / 32u; ++g) {
        const float x = src[g * 32u + lane];
        const float m = simd_max(fabs(x));
        const float scale = m > 0.0f ? m / (b4 ? 7.0f : 127.0f) : 1.0f;
        const int v = int(rint(precise::divide(x, scale)));
        if (!b4) {
            ((device char*)q)[g * 32u + lane] = char(v);
        } else if ((lane & 1u) == 0u) {  // value lane + 1 read from the source, not shuffled from a neighbour lane
            const int hi = int(rint(precise::divide(src[g * 32u + lane + 1u], scale)));
            q[(g * 32u + lane) >> 1u] = uchar((v & 0xf) | ((hi & 0xf) << 4));
        }
        if (lane == 0u) sc[g] = scale;
    }
}

// Test only (tests/test_ink_kv_row.mm): position 0 of a row read back through both read paths, out[0 .. n) by
// ink_kv8_load4 and out[n .. 2n) by ink_kv8_value, n = 2 * nkv * hd, K before V per head
kernel void inkling_kv_read_test(device const half* kv [[buffer(0)]], device float* out [[buffer(1)]],
                                 constant InklingAttnParams& P [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    const uint per_vec = P.hd / 4u, vecs = 2u * P.nkv;
    if (t >= vecs * per_vec) return;
    const uint vec = t / per_vec, i4 = t % per_vec, n = vecs * P.hd;
    const InkKv8Vec e = ink_kv8_vec(kv, P, 0u, vec >> 1u, (vec & 1u) != 0u);
    const float4 x = ink_kv8_load4(e, i4);
    for (uint j = 0; j < 4u; ++j) {
        out[vec * P.hd + i4 * 4u + j] = x[j];
        out[n + vec * P.hd + i4 * 4u + j] = ink_kv8_value(e, i4 * 4u + j);
    }
}
