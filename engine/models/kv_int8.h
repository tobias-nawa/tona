// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The int8 KV cache row, shared by the CPU oracle and the GPU backends so that all of them write and read the same
// bytes. One row holds one position of one cache slot: per KV head K (hd int8) and V (hd int8), then behind all heads
// the f32 scales, one per 32 values (K scales then V scales, per head). This is the row of the HIP Mega models
// (hip/kernels/fattn_tile.h, ops/mega_op_fattn.h); hd must be a multiple of 32.
// Rounding: scale = max|x| / 127 of the 32 values (1 for an all-zero group), q = round-to-nearest-even(x / scale), read
// back as q * scale. Device code and host code call the same functions, so a write and a read cannot round apart.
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

constexpr int kGroup = 32;  // values per scale
constexpr int kLevels = 127;

// Bytes of one scale-less int8 vector (K or V of one head) and the number of scales it has
TONA_KV8_CONSTEXPR int scales_per_vec(int hd) { return hd / kGroup; }

// Row bytes of one position of one slot: int8 K and V of every head, then the f32 scales
TONA_KV8_CONSTEXPR int64_t row_bytes(int nkv, int hd) {
    return (int64_t)nkv * 2 * hd + (int64_t)nkv * 2 * scales_per_vec(hd) * (int64_t)sizeof(float);
}
// The f16 row of the same slot, for the size comparison and the planner
TONA_KV8_CONSTEXPR int64_t f16_row_bytes(int nkv, int hd) { return (int64_t)nkv * 2 * hd * 2; }

// Offsets in a row
TONA_KV8_CONSTEXPR int64_t vec_offset(int hd, int head, bool is_v) { return (int64_t)head * 2 * hd + (is_v ? hd : 0); }
TONA_KV8_CONSTEXPR int64_t scale_offset(int nkv, int hd, int head, bool is_v) {
    return (int64_t)nkv * 2 * hd + ((int64_t)head * 2 + (is_v ? 1 : 0)) * scales_per_vec(hd) * (int64_t)sizeof(float);
}

TONA_KV8_FN float scale_of(float max_abs) { return max_abs > 0.0f ? max_abs / (float)kLevels : 1.0f; }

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

// K and V rows [nkv][hd] of one position into the row at r
TONA_KV8_FN void write_row(const float* k, const float* v, int nkv, int hd, uint8_t* r) {
    for (int h = 0; h < nkv; h++) {
        quantize_vec(k + (int64_t)h * hd, hd, (int8_t*)(r + vec_offset(hd, h, false)),
                     (float*)(r + scale_offset(nkv, hd, h, false)));
        quantize_vec(v + (int64_t)h * hd, hd, (int8_t*)(r + vec_offset(hd, h, true)),
                     (float*)(r + scale_offset(nkv, hd, h, true)));
    }
}

// Value d of the K or V vector of a head
TONA_KV8_FN float read_value(const uint8_t* r, int nkv, int hd, int head, bool is_v, int d) {
    const float* sc = (const float*)(r + scale_offset(nkv, hd, head, is_v));
    return dequantize(((const int8_t*)(r + vec_offset(hd, head, is_v)))[d], sc[d / kGroup]);
}

// x [n_vec][hd] replaced by what the cache would hand back (the oracle's model of the write and read)
TONA_KV8_FN void round_trip(float* x, int n_vec, int hd) {
    for (int i = 0; i < n_vec; i++)
        for (int g = 0; g < hd / kGroup; g++) {
            float* p = x + (int64_t)i * hd + (int64_t)g * kGroup;
            float m = 0.0f;
            for (int j = 0; j < kGroup; j++) m = (p[j] < 0.0f ? -p[j] : p[j]) > m ? (p[j] < 0.0f ? -p[j] : p[j]) : m;
            const float sc = scale_of(m);
            for (int j = 0; j < kGroup; j++) p[j] = dequantize(quantize(p[j], sc), sc);
        }
}

// Format of a stored KV state. A saved state (stash, prompt cache on SSD, session file) carries this tag; a reader
// accepts only the tag it writes, so a state of the other format is refused and never read as the wrong one.
enum class StateFormat : uint32_t { F16 = 1, Int8 = 2 };

// Fingerprint of the layout, so that a change of group size, level count or row order also invalidates old states
constexpr uint64_t layout_fingerprint(StateFormat f, int nkv, int hd) {
    uint64_t h = 1469598103934665603ull;  // FNV-1a over the fields
    const uint64_t fields[] = {
        (uint64_t)f,       (uint64_t)nkv,
        (uint64_t)hd,      (uint64_t)kGroup,
        (uint64_t)kLevels, f == StateFormat::Int8 ? (uint64_t)row_bytes(nkv, hd) : (uint64_t)f16_row_bytes(nkv, hd)};
    for (uint64_t v : fields)
        for (int i = 0; i < 8; i++) h = (h ^ ((v >> (8 * i)) & 0xff)) * 1099511628211ull;
    return h;
}

}  // namespace tona::kv8
