// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unified RDNA4 WMMA Split-K GQA-12 decode attention for Kolibri 1.1 (both f16 sliding ring and NVFP4 sparse gather).
// Reuses fa::Tile<128> (fattn_tile.h) inside c.sm with zero extra LDS bytes.
#pragma once

#include <cmath>
#include <cstdint>

#include "backends/hip/kernels/fattn_tile.h"
#include "backends/hip/kernels/ops/mega_op_common.h"
#include "backends/hip/models/kolibri1/nvfp4_dev.h"

namespace tona::gpu {
namespace {

inline constexpr int kKolibriSpl = 32;
inline constexpr int kKolibriHd = 128;

// Chunk size depends solely on n_cells (never on c.nb) so rounding is bit-identical across pass widths 1..8.
__device__ __forceinline__ int kolibri_attn_chunk(int n_cells) {
    const int per = (n_cells + kKolibriSpl - 1) / kKolibriSpl;
    const int ch = ((per + fa::CC - 1) / fa::CC) * fa::CC;
    return ch < fa::CC ? fa::CC : ch;
}

__device__ __forceinline__ fa::half8 kolibri_unpack8_f16(const uint8_t* head, int gq) {
    const float sc = kolibri::e4m3_decode(head[64 + (gq >> 1)]);
    const uint32_t w = *reinterpret_cast<const uint32_t*>(head + gq * 4);
    fa::half8 out;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const uint32_t b = (w >> (j * 8)) & 0xffu;
        out[2 * j] = (_Float16)(kolibri::e2m1_decode((uint8_t)(b & 0x0fu)) * sc);
        out[2 * j + 1] = (_Float16)(kolibri::e2m1_decode((uint8_t)(b >> 4)) * sc);
    }
    return out;
}

struct KolibriRingSrc {
    const _Float16* ring;
    int nkv, kvh, rcap;
};

__device__ __forceinline__ void kolibri_stage_ring(const KolibriRingSrc& s, int base_slot, int cn,
                                                   const fa::Lds<kKolibriHd>& l) {
    using G = fa::Geo<kKolibriHd>;
    const int cc = (int)(threadIdx.x & 15), gq = (int)(threadIdx.x >> 4);
    if (gq >= G::GROUPS) return;
    fa::half8 kh8 = {}, vh8 = {};
    if (cc < cn) {
        int slot = base_slot + cc;
        if (slot >= s.rcap) slot -= s.rcap;
        const _Float16* row = s.ring + (int64_t)slot * 2 * s.nkv * kKolibriHd;
        kh8 = *reinterpret_cast<const fa::half8*>(row + (int64_t)s.kvh * kKolibriHd + gq * 8);
        vh8 = *reinterpret_cast<const fa::half8*>(row + (int64_t)(s.nkv + s.kvh) * kKolibriHd + gq * 8);
    }
    *reinterpret_cast<fa::half8*>(&l.Ks[cc * G::LQ + gq * 8]) = kh8;
#pragma unroll
    for (int j = 0; j < 8; j++) l.Vt[(gq * 8 + j) * fa::CC + cc] = vh8[j];
}

struct KolibriNvfp4Src {
    const uint8_t* kv;
    const int32_t* cells;
    int64_t kv_stride;
    int nkv, kvh;
};

__device__ __forceinline__ void kolibri_stage_nvfp4(const KolibriNvfp4Src& s, int c0, int cn,
                                                    const fa::Lds<kKolibriHd>& l) {
    using G = fa::Geo<kKolibriHd>;
    const int cc = (int)(threadIdx.x & 15), gq = (int)(threadIdx.x >> 4);
    if (gq >= G::GROUPS) return;
    fa::half8 kh8 = {}, vh8 = {};
    if (cc < cn) {
        const uint8_t* row = s.kv + (int64_t)s.cells[c0 + cc] * s.kv_stride;
        kh8 = kolibri_unpack8_f16(row + (int64_t)s.kvh * kolibri::kNvfp4HeadBytes, gq);
        vh8 = kolibri_unpack8_f16(row + (int64_t)(s.nkv + s.kvh) * kolibri::kNvfp4HeadBytes, gq);
    }
    *reinterpret_cast<fa::half8*>(&l.Ks[cc * G::LQ + gq * 8]) = kh8;
#pragma unroll
    for (int j = 0; j < 8; j++) l.Vt[(gq * 8 + j) * fa::CC + cc] = vh8[j];
}

struct KolibriSplitMeta {
    int b, kvh, nh, nkv, s;
};

__device__ __forceinline__ void kolibri_store_part(const KolibriSplitMeta& t, const fa::Lds<kKolibriHd>& l,
                                                   const fa::float8& acc, float* part, int lane) {
    const int w = (int)(threadIdx.x / WAVE), r16 = lane & 15, kh = (lane >> 4) * 8, g = t.nh / t.nkv;
    if (w < fa::Geo<kKolibriHd>::OUT_WAVES) {
#pragma unroll
        for (int e = 0; e < 8; e++)
            if (kh + e < g)
                part[(((int64_t)t.b * t.nh + t.kvh * g + kh + e) * kKolibriSpl + t.s) * (kKolibriHd + 2) + w * 16 +
                     r16] = acc[e];
    }
    if ((int)threadIdx.x < g) {
        float* dst =
            part + (((int64_t)t.b * t.nh + t.kvh * g + (int)threadIdx.x) * kKolibriSpl + t.s) * (kKolibriHd + 2);
        dst[kKolibriHd] = l.mrow[threadIdx.x], dst[kKolibriHd + 1] = l.lrow[threadIdx.x];
    }
}

__device__ __forceinline__ void kolibri_wmma_step(const fa::half8 (&qa)[fa::Geo<kKolibriHd>::STEPS],
                                                  const fa::Lds<kKolibriHd>& l, fa::float8& acc, int cn, int lane) {
    lds_sync();
    fa::scores<kKolibriHd>(qa, l, lane);
    lds_sync();
    fa::softmax<kKolibriHd>(l, cn, lane);
    lds_sync();
    fa::accumulate<kKolibriHd>(acc, l, lane);
}

// p[0] partials, p[1] o, p[2] q_o.q, p[3] q_o.meta; i[0]=nh, i[1]=mode (0: sliding with win=i[2], 1: sparse n_cells).
__device__ __noinline__ void op_kolibri_attn_merge(const MegaOp& op, const Ctx& c) {
    constexpr int NS = kKolibriHd / 32;
    const float* part = (const float*)op.p[0];
    float* o = (float*)op.p[1];
    int8_t* qo = (int8_t*)op.p[2];
    Q8Meta* qm = (Q8Meta*)op.p[3];
    const int nh = op.i[0], is_sparse = op.i[1], win = op.i[2];
    const int64_t os = (int64_t)nh * kKolibriHd;
    for (int64_t g = c.gw; g < (int64_t)c.nb * nh * NS; g += c.GW) {
        const int k = (int)(g % NS), h = (int)(g / NS % nh), b = (int)(g / NS / nh);
        const int64_t pos = c.pos + b;
        const int n_cells = is_sparse ? c.P->n_cells[c.r0 + b] : (int)(pos + 1 < win ? pos + 1 : win);
        const int ch = kolibri_attn_chunk(n_cells);
        const int ns = (n_cells + ch - 1) / ch;
        const float* src = part + ((int64_t)b * nh + h) * kKolibriSpl * (kKolibriHd + 2);
        float M = -INFINITY;
        for (int s = 0; s < ns; s++) M = fmaxf(M, src[s * (kKolibriHd + 2) + kKolibriHd]);
        const int e = c.lane + 32 * k;
        float L = 0.0f, a = 0.0f;
        for (int s = 0; s < ns; s++) {
            const float w = __expf(src[s * (kKolibriHd + 2) + kKolibriHd] - M);
            L += w * src[s * (kKolibriHd + 2) + kKolibriHd + 1];
            a += w * src[s * (kKolibriHd + 2) + e];
        }
        const float ov = L > 0.0f ? a / L : 0.0f;
        const int64_t idx = (int64_t)b * os + (int64_t)h * kKolibriHd + e;
        o[idx] = ov;
        if (qo) wave_q8(ov, idx, qo, qm);
    }
}

static_assert(fa::Geo<kKolibriHd>::BYTES <= SM_FLOATS * 4, "Kolibri WMMA tile must fit inside c.sm");

}  // namespace
}  // namespace tona::gpu
