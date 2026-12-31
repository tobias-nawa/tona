// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The quantized KV cache row, shared by the CPU oracle and the GPU backends so that all of them write and read the same
// bytes. One row holds one position of one cache slot: per KV head K (hd values) and V (hd values), then behind all
// heads the f32 scales, one per 32 values (K scales then V scales, per head). K and V each take 8 bits (an int8 per
// value) or 4 bits (two values per byte, the even index in the low nibble, two's complement, levels -7..7); the pair is
// a RowFormat. Int8 is the row of the HIP Mega models (hip/kernels/fattn_tile.h, ops/mega_op_fattn.h); hd must be a
// multiple of 32.
// Rounding: scale = max|x| / levels of the 32 values (1 for an all-zero group; 127 levels for 8 bit, 7 for 4 bit),
// q = round-to-nearest-even(x / scale), read back as q * scale. Device code and host code call the same functions, so a
// write and a read cannot round apart, and the CPU oracle rounds through the same bytes.
// No HIP or CUDA headers: unit tests cover the arithmetic without a GPU.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define TONA_KV8_FN __host__ __device__ inline
#define TONA_KV8_CONSTEXPR __host__ __device__ constexpr  // nvcc takes a constexpr function as host-only otherwise
#else
#define TONA_KV8_FN inline
#define TONA_KV8_CONSTEXPR constexpr
#endif

namespace tona::kv8 {

constexpr int kGroup = 32;    // values per scale
constexpr int kLevels = 127;  // 8 bit
constexpr int kLevels4 = 7;   // 4 bit: 15 levels, -7..7

// Bits of K and of V per value: 8 or 4
struct RowFormat {
    int k_bits = 8, v_bits = 8;
    constexpr bool operator==(const RowFormat&) const = default;
    TONA_KV8_CONSTEXPR int bits(bool is_v) const { return is_v ? v_bits : k_bits; }
};
inline constexpr RowFormat kInt8{8, 8};
inline constexpr RowFormat kInt4{4, 4};
inline constexpr RowFormat kK8V4{8, 4};

TONA_KV8_CONSTEXPR int levels_of(int bits) { return bits == 4 ? kLevels4 : kLevels; }
// Bytes of one vector of hd values without its scales
TONA_KV8_CONSTEXPR int vec_bytes(int hd, int bits) { return hd * bits / 8; }

// Bytes of one scale-less int8 vector (K or V of one head) and the number of scales it has
TONA_KV8_CONSTEXPR int scales_per_vec(int hd) { return hd / kGroup; }

// Row bytes of one position of one slot: int8 K and V of every head, then the f32 scales
TONA_KV8_CONSTEXPR int64_t row_bytes(int nkv, int hd, RowFormat f = kInt8) {
    return (int64_t)nkv * (vec_bytes(hd, f.k_bits) + vec_bytes(hd, f.v_bits)) +
           (int64_t)nkv * 2 * scales_per_vec(hd) * (int64_t)sizeof(float);
}
// The f16 row of the same slot, for the size comparison and the planner
TONA_KV8_CONSTEXPR int64_t f16_row_bytes(int nkv, int hd) { return (int64_t)nkv * 2 * hd * 2; }

// Offsets in a row
TONA_KV8_CONSTEXPR int64_t vec_offset(int hd, int head, bool is_v, RowFormat f = kInt8) {
    const int kb = vec_bytes(hd, f.k_bits);
    return (int64_t)head * (kb + vec_bytes(hd, f.v_bits)) + (is_v ? kb : 0);
}
TONA_KV8_CONSTEXPR int64_t scale_offset(int nkv, int hd, int head, bool is_v, RowFormat f = kInt8) {
    return (int64_t)nkv * (vec_bytes(hd, f.k_bits) + vec_bytes(hd, f.v_bits)) +
           ((int64_t)head * 2 + (is_v ? 1 : 0)) * scales_per_vec(hd) * (int64_t)sizeof(float);
}

TONA_KV8_FN float scale_of(float max_abs, int levels = kLevels) {
    return max_abs > 0.0f ? max_abs / (float)levels : 1.0f;
}

// rintf rounds to nearest even in host and device code (the device maps it to cvt.rni and v_rndne_f32), and it needs no
// device-only intrinsic, so the same function compiles in a host translation unit and in a .cu or HIP file
TONA_KV8_FN int8_t quantize(float x, float scale) { return (int8_t)(int)rintf(x / scale); }

TONA_KV8_FN float dequantize(int8_t q, float scale) { return (float)q * scale; }

// One vector of n values (n a multiple of kGroup) into n int8 and n / kGroup scales
TONA_KV8_FN void quantize_vec(const float* x, int n, int8_t* q, float* scale) {
    for (int g = 0; g < n / kGroup; g++) {
        float m = 0.0f;
        for (int i = 0; i < kGroup; i++) {
            const float a = x[g * kGroup + i] < 0.0f ? -x[g * kGroup + i] : x[g * kGroup + i];
            m = a > m ? a : m;
        }
        const float sc = scale_of(m);
        scale[g] = sc;
        for (int i = 0; i < kGroup; i++) q[g * kGroup + i] = quantize(x[g * kGroup + i], sc);
    }
}

// The byte that holds two 4-bit values: q0 (even index) in the low nibble, q1 in the high one. Device code uses it to
// build the whole byte in one lane
TONA_KV8_FN uint8_t pack_pair(int q0, int q1) { return (uint8_t)((q0 & 0xf) | ((q1 & 0xf) << 4)); }

// The signed value of nibble i (0 .. 7, nibble 0 lowest) of a word: a bit-field extract with sign
TONA_KV8_FN int nibble_of(uint32_t w, int i) { return (int)(w << (28 - 4 * i)) >> 28; }

// Four consecutive 4-bit values (16 bits, even index lowest) as four sign-extended int8 in one word, value 0 lowest
TONA_KV8_FN uint32_t unpack4_i8x4(uint32_t w16) {
    uint32_t q = 0;
    for (int i = 0; i < 4; i++) q |= ((uint32_t)nibble_of(w16, i) & 0xffu) << (8 * i);
    return q;
}

// Value d of a stored vector of `bits` per value: the sign-extended int8, or the signed nibble (even d low)
TONA_KV8_FN int8_t load_q(const uint8_t* vec, int bits, int d) {
    if (bits == 8) return (int8_t)vec[d];
    return (int8_t)nibble_of(vec[d >> 1], d & 1);
}

// Store q (-7..7 for 4 bit) as value d of a vector; the other half of a shared byte is left as it is. This is a
// read-modify-write of a shared byte: two threads that hold the two values of one byte would lose one of them. Device
// code builds the whole byte (or word) in one lane and writes it once, and never calls store_q or pack_vec from lanes
// that split a vector by value.
TONA_KV8_FN void store_q(uint8_t* vec, int bits, int d, int8_t q) {
    if (bits == 8) {
        vec[d] = (uint8_t)q;
        return;
    }
    const uint8_t n = (uint8_t)q & 0xf;
    vec[d >> 1] = (d & 1) ? (uint8_t)((vec[d >> 1] & 0x0f) | (n << 4)) : (uint8_t)((vec[d >> 1] & 0xf0) | n);
}

// One vector of n values (a multiple of kGroup) into packed values of `bits` and n / kGroup scales
TONA_KV8_FN void pack_vec(const float* x, int n, uint8_t* out, float* scale, int bits) {
    for (int g = 0; g < n / kGroup; g++) {
        float m = 0.0f;
        for (int i = 0; i < kGroup; i++) {
            const float a = x[g * kGroup + i] < 0.0f ? -x[g * kGroup + i] : x[g * kGroup + i];
            m = a > m ? a : m;
        }
        const float sc = scale_of(m, levels_of(bits));
        scale[g] = sc;
        for (int i = 0; i < kGroup; i++) store_q(out, bits, g * kGroup + i, quantize(x[g * kGroup + i], sc));
    }
}

// K and V rows [nkv][hd] of one position into the row at r
TONA_KV8_FN void write_row(const float* k, const float* v, int nkv, int hd, uint8_t* r, RowFormat f = kInt8) {
    for (int h = 0; h < nkv; h++) {
        pack_vec(k + (int64_t)h * hd, hd, r + vec_offset(hd, h, false, f),
                 (float*)(r + scale_offset(nkv, hd, h, false, f)), f.k_bits);
        pack_vec(v + (int64_t)h * hd, hd, r + vec_offset(hd, h, true, f),
                 (float*)(r + scale_offset(nkv, hd, h, true, f)), f.v_bits);
    }
}

// Shape of a row: heads, head size and the format
struct RowShape {
    int nkv, hd;
    RowFormat f = kInt8;
};

// Value d of the K or V vector of a head
TONA_KV8_FN float read_value(const uint8_t* r, RowShape s, int head, bool is_v, int d) {
    const float* sc = (const float*)(r + scale_offset(s.nkv, s.hd, head, is_v, s.f));
    return dequantize(load_q(r + vec_offset(s.hd, head, is_v, s.f), s.f.bits(is_v), d), sc[d / kGroup]);
}
TONA_KV8_FN float read_value(const uint8_t* r, int nkv, int hd, int head, bool is_v, int d) {
    return read_value(r, RowShape{nkv, hd}, head, is_v, d);
}

// x [n_vec][hd] replaced by what the cache would hand back (the oracle's model of the write and read), with `levels`
// per sign (127 for 8 bit, 7 for 4 bit)
TONA_KV8_FN void round_trip(float* x, int n_vec, int hd, int levels = kLevels) {
    for (int i = 0; i < n_vec; i++)
        for (int g = 0; g < hd / kGroup; g++) {
            float* p = x + (int64_t)i * hd + (int64_t)g * kGroup;
            float m = 0.0f;
            for (int j = 0; j < kGroup; j++) m = (p[j] < 0.0f ? -p[j] : p[j]) > m ? (p[j] < 0.0f ? -p[j] : p[j]) : m;
            const float sc = scale_of(m, levels);
            for (int j = 0; j < kGroup; j++) p[j] = dequantize(quantize(p[j], sc), sc);
        }
}

// Format of a stored KV state. A saved state (stash, prompt cache on SSD, session file) carries this tag; a reader
// accepts only the tag it writes, so a state of the other format is refused and never read as the wrong one.
enum class StateFormat : uint32_t {
    None = 0,  // no setting value: a table row that has no start format (a model with one native cache format)
    F16 = 1,
    Int8 = 2,
    Int4 = 3 /* K4V4 */,
    K8V4 = 4
};

// The row of a quantized state format (F16 has no such row)
constexpr RowFormat row_format_of(StateFormat f) {
    return f == StateFormat::Int4 ? kInt4 : f == StateFormat::K8V4 ? kK8V4 : kInt8;
}
constexpr bool is_quantized(StateFormat f) { return f != StateFormat::None && f != StateFormat::F16; }

// The name the status text shows (Info::kv_format)
constexpr const char* state_name(StateFormat f) {
    return f == StateFormat::None   ? "none"
           : f == StateFormat::F16  ? "F16"
           : f == StateFormat::Int8 ? "int8"
           : f == StateFormat::Int4 ? "int4"
                                    : "k8v4";
}

// Fingerprint of the layout, so that a change of group size, level count or row order also invalidates old states
constexpr uint64_t layout_fingerprint(StateFormat f, int nkv, int hd) {
    uint64_t h = 1469598103934665603ull;  // FNV-1a over the fields
    const RowFormat rf = row_format_of(f);
    const uint64_t fields[] = {(uint64_t)f,
                               (uint64_t)nkv,
                               (uint64_t)hd,
                               (uint64_t)kGroup,
                               (uint64_t)levels_of(rf.k_bits),
                               (uint64_t)levels_of(rf.v_bits),
                               is_quantized(f) ? (uint64_t)row_bytes(nkv, hd, rf) : (uint64_t)f16_row_bytes(nkv, hd)};
    for (uint64_t v : fields)
        for (int i = 0; i < 8; i++) h = (h ^ ((v >> (8 * i)) & 0xff)) * 1099511628211ull;
    return h;
}

}  // namespace tona::kv8
