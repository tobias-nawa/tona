// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Full-context attention of the megakernel (Ornith, Bolt): every cached position is attended, no indexer, no top-k.
// Three steps: prepare (split q and gate, optional QK norm and RoPE, K and V into the int8 cache), split-K partial
// results per (token, KV head, chunk of positions) on WMMA, merge of the partials with the optional sigmoid gate. The
// head size, the gate, the QK norm and the RoPE are template parameters (FattnCfg), so a model's kernel contains only
// what it runs. The tile is shared with the prefill kernel (fattn_tile.h). Part of the kernel translation unit
// (arch/<name>/kernel.hip, no -fgpu-rdc); only the profiles of architectures with full attention include it.
#pragma once

#include "backends/hip/kernels/fattn_tile.h"
#include "backends/hip/kernels/ops/mega_op_common.h"

namespace tona::gpu {
namespace {

struct FattnCfg {
    int hd;        // head size: 128 or 256
    bool gate;     // attn_q holds [q, gate] per head; the output is multiplied by sigmoid(gate)
    bool qk_norm;  // RMSNorm of the q and k heads with their weights, before RoPE
    bool rope;     // NeoX RoPE on the first 64 dimensions (the YaRN table of the unit), q and k
    // RoPE position = cache index + the M-RoPE delta of the sequence (images in the prompt). Only profiles with a
    // vision tower set it; the others compile without the read, so their code is that of a text-only kernel.
    bool mrope = false;
};

// Chunks per (token, head) and their smallest size. The size depends on the number of positions only, never on the
// tokens in the pass, so a token's rounding does not depend on the width of the pass. FA_SPL bounds the partial
// buffer: nb * nh * FA_SPL * (hd + 2) floats whatever the context (262,144 positions: 4,096 per chunk).
constexpr int FA_SPL = 64, FA_CH_MIN = 64;

__device__ __forceinline__ int fa_chunk(int64_t n_cells) {
    const int64_t per = (n_cells + FA_SPL - 1) / FA_SPL;
    return (int)std::max<int64_t>(FA_CH_MIN, (per + fa::CC - 1) / fa::CC * fa::CC);
}

// Values of the lane: v[k] = src[lane + 32 k], then optionally RMSNorm ⊙ w and RoPE (pairs lane, lane + 32)
template <int NV, bool NORM, bool ROPE>
__device__ __forceinline__ void prep_vec(const float* src, const float* w, int64_t pos, const MegaOp& op,
                                         float (&v)[NV]) {
    const int lane = threadIdx.x % WAVE;
    float ss = 0;
#pragma unroll
    for (int k = 0; k < NV; k++) v[k] = src[lane + 32 * k], ss += v[k] * v[k];
    if constexpr (NORM) {
        const float scale = rsqrtf(wave_sum(ss) / (NV * 32) + op.f[0]);
#pragma unroll
        for (int k = 0; k < NV; k++) v[k] *= scale * w[lane + 32 * k];
    }
    if constexpr (ROPE) rope_pair_yarn(v[0], v[1], lane, pos, op.f[1]);
}

// 32 x NV values of a wave -> int8 with a scale per 32 (group k = v[k] of all lanes), as wave_q8_256
template <int NV>
__device__ __forceinline__ void prep_q8(const float (&v)[NV], int8_t* q, float* scale) {
    const int lane = threadIdx.x % WAVE;
#pragma unroll
    for (int k = 0; k < NV; k++) {
        const float m = wave_max(fabsf(v[k]));
        const float sc = m > 0 ? m / 127.0f : 1.0f;
        q[lane + 32 * k] = (int8_t)__float2int_rn(v[k] / sc);
        if (lane == k) scale[k] = sc;
    }
}

// op: p[0] attn_q output per token (nh * hd, or nh * 2 hd with gate), p[1] q out [nb][nh][hd], p[2] gate out, p[3] q
// norm weights, p[4] k [nb][nkv][hd], p[5] k norm weights, p[11] int8 cache, p[12] v [nb][nkv][hd]; i[0] nh, i[1] nkv,
// i[6] cache row bytes; f[0] eps, f[1] RoPE base. A cache split by position (kv_place.h): p[13] the pinned part, i[7]
// the cells before it (p[11]). One wave per q head, K head and V head of every token. rpos: the RoPE position (the
// cache index plus the M-RoPE offset of the sequence, MegaParams::rdelta); the cache index of K and V stays pos.
template <FattnCfg Cfg>
__device__ __forceinline__ void fattn_prep_q(const MegaOp& op, const Ctx& c, int b, int u, int64_t rpos) {
    constexpr int HD = Cfg.hd, NV = HD / 32;
    const int nh = op.i[0];
    const int64_t stride = (Cfg.gate ? 2 : 1) * HD;
    const float* qf = (const float*)op.p[0] + ((int64_t)b * nh + u) * stride;
    float v[NV];
    prep_vec<NV, Cfg.qk_norm, Cfg.rope>(qf, (const float*)op.p[3], rpos, op, v);
    float* qn = (float*)op.p[1] + ((int64_t)b * nh + u) * HD;
#pragma unroll
    for (int k = 0; k < NV; k++) qn[c.lane + 32 * k] = v[k];
    if constexpr (Cfg.gate) {
        float* g = (float*)op.p[2] + ((int64_t)b * nh + u) * HD;
        for (int i = c.lane; i < HD; i += WAVE) g[i] = qf[HD + i];
    }
}

template <FattnCfg Cfg>
__device__ __forceinline__ void fattn_prep_kv(const MegaOp& op, int b, int u, int64_t pos, int64_t rpos) {
    constexpr int HD = Cfg.hd, NV = HD / 32, NS = HD / 32;
    const int nh = op.i[0], nkv = op.i[1];
    const bool is_v = u >= nh + nkv;
    const int h = u - nh - (is_v ? nkv : 0);
    const float* src = (const float*)(is_v ? op.p[12] : op.p[4]) + ((int64_t)b * nkv + h) * HD;
    float v[NV];
    if (is_v)
        prep_vec<NV, false, false>(src, nullptr, rpos, op, v);
    else
        prep_vec<NV, Cfg.qk_norm, Cfg.rope>(src, (const float*)op.p[5], rpos, op, v);
    const bool cold = op.p[13] && pos >= op.i[7];
    uint8_t* r = cold ? (uint8_t*)op.p[13] + (pos - op.i[7]) * op.i[6] : (uint8_t*)op.p[11] + pos * op.i[6];
    prep_q8<NV>(v, (int8_t*)r + (int64_t)h * 2 * HD + (is_v ? HD : 0),
                (float*)(r + (int64_t)nkv * 2 * HD) + h * 2 * NS + (is_v ? NS : 0));
}

template <FattnCfg Cfg>
__device__ __noinline__ void op_fattn_prep(const MegaOp& op, const Ctx& c) {
    const int nh = op.i[0], per = nh + 2 * op.i[1];
    int64_t rdelta = 0;
    if constexpr (Cfg.mrope) rdelta = op.seq >= 0 ? c.P->srdelta[op.seq] : c.P->rdelta;
    for (int64_t u0 = c.gw; u0 < (int64_t)c.nb * per; u0 += c.GW) {
        const int b = (int)(u0 / per), u = (int)(u0 % per);
        if (u < nh)
            fattn_prep_q<Cfg>(op, c, b, u, c.pos + b + rdelta);
        else
            fattn_prep_kv<Cfg>(op, b, u, c.pos + b, c.pos + b + rdelta);
    }
}

// op.i[2]: 0 = the tile of the card, 1 = one token per tile, 2 = packed rows (tests of the other choice). RDNA3 takes
// one token per tile: its packed rows do not give the bits of width 1 (test_gpu_fattn on the V710: 17 of 27 decode
// cases differ packed, 0 unpacked; RDNA4 gives them). The first differing stage is the P x V product
// (test_gpu_fattn_stages); a repair that makes it bit-equal gave no speed gain, see
// research/measurements/2026-12-24-rdna3-packed-attention-tile.md
__device__ __forceinline__ int fattn_tstep(const MegaOp& op, const Ctx& c, int g, int& g_sh) {
    const bool pow2_g = g > 0 && (g & (g - 1)) == 0;
    g_sh = pow2_g ? __ffs(g) - 1 : 0;
    const int max_t = pow2_g ? (16 >> g_sh) : 1;
#ifdef TONA_HIP_RDNA3
    const bool card_packs = false;
#else
    const bool card_packs = true;
#endif
    const bool wanted = op.i[2] == 2 || (op.i[2] == 0 && card_packs);
    const bool pack = wanted && max_t >= 2 && c.nb >= 2 && fa_chunk(c.pos + 1) == fa_chunk(c.pos + c.nb);
    return pack ? std::min(max_t, c.nb) : 1;
}

template <int HD>
__device__ __forceinline__ void fattn_store(const MegaOp& op, const Ctx& c, int it, const fa::Lds<HD> l,
                                            const fa::float8& acc, int lane) {
    const int nh = op.i[0], nkv = op.i[1], g = nh / nkv;
    int g_sh = 0;
    const int t_step = fattn_tstep(op, c, g, g_sh);
    const int b0 = (it / FA_SPL / nkv) * t_step;
    const int nt = std::min(t_step, c.nb - b0);
    const int kvh = it / FA_SPL % nkv, s = it % FA_SPL;
    float* part = (float*)op.p[2];
    const int w = threadIdx.x / WAVE, r16 = lane & 15, kh = (lane >> 4) * 8;
    const int rows = nt * g, g_mask = g - 1;
    if (w < fa::Geo<HD>::OUT_WAVES) {
#pragma unroll
        for (int e = 0; e < 8; e++) {
            const int row = kh + e;
            if (row < rows) {
                const int b = nt > 1 ? b0 + (row >> g_sh) : b0;
                const int gh = nt > 1 ? (row & g_mask) : row;
                part[(((int64_t)b * nh + kvh * g + gh) * FA_SPL + s) * (HD + 2) + w * 16 + r16] = acc[e];
            }
        }
    }
    if ((int)threadIdx.x < rows) {
        const int b = nt > 1 ? b0 + ((int)threadIdx.x >> g_sh) : b0;
        const int gh = nt > 1 ? ((int)threadIdx.x & g_mask) : (int)threadIdx.x;
        float* dst = part + (((int64_t)b * nh + kvh * g + gh) * FA_SPL + s) * (HD + 2);
        dst[HD] = l.mrow[threadIdx.x], dst[HD + 1] = l.lrow[threadIdx.x];
    }
}

// op: p[0] q [nb][nh][hd], p[1] int8 cache, p[2] partials, p[3] its pinned part from the cell i[5] on (null: not
// split); i[0] nh, i[1] nkv, i[2] tile choice (0 card default; see fattn_tstep), i[4] cache row bytes; f[0] scale.
// Packs up to 16 / g tokens into the 16-row WMMA tile when g is a power of two <= 8 and all tokens share the same chunk
// size, reading K and V once per packed group (bit-identical to width 1 on RDNA4, not on RDNA3). Task indices are
// recomputed at store time so zero extra VGPRs stay live across fa::step.
template <FattnCfg Cfg>
__device__ __noinline__ void op_fattn_split(const MegaOp& op, const Ctx& c) {
    constexpr int HD = Cfg.hd;
    const int nh = op.i[0], nkv = op.i[1], g = nh / nkv;
    int g_sh = 0;
    const int t_step = fattn_tstep(op, c, g, g_sh);
    const int n_groups = t_step > 1 ? (c.nb + t_step - 1) / t_step : c.nb;
    const fa::Lds<HD> l = fa::lds_of<HD>(c.sm);
    const int lane = c.lane;
    for (int it = blockIdx.x; it < n_groups * nkv * FA_SPL; it += gridDim.x) {
        const int b0 = (it / FA_SPL / nkv) * t_step;
        const int nt = std::min(t_step, c.nb - b0);
        const int kvh_i = it / FA_SPL % nkv, s = it % FA_SPL;
        const int64_t n_cells_max = c.pos + b0 + nt;
        const int ch = fa_chunk(c.pos + b0 + 1);
        const int64_t cs = (int64_t)s * ch;
        if (cs >= n_cells_max) continue;
        const int64_t ce = std::min<int64_t>(n_cells_max, cs + ch);
        const int r16 = lane & 15;
        const int r_tb = nt > 1 ? (r16 >> g_sh) : 0;
        const int r_gh = nt > 1 ? (r16 & (g - 1)) : r16;
        const float* qr = (r_tb < nt && r_gh < g)
                              ? (const float*)op.p[0] + ((int64_t)(b0 + r_tb) * nh + kvh_i * g + r_gh) * HD
                              : nullptr;
        const int w_tb = nt > 1 ? ((int)(threadIdx.x >> 5) >> g_sh) : 0;
        const int64_t n_cells_w = c.pos + b0 + w_tb + 1;
        const int tail_sub =
            __builtin_amdgcn_readfirstlane(w_tb >= nt ? (1 << 29) : (ce > n_cells_w ? (int)(ce - n_cells_w) : 0));
        fa::half8 qa[fa::Geo<HD>::STEPS] = {};
        fa::load_q<HD>(qr, op.f[0], qa, lane);
        lds_sync();  // the LDS of the previous task is free
        fa::reset_rows(l.mrow, l.lrow);
        fa::float8 acc = {};
        const fa::KvHead kvh{(const uint8_t*)op.p[1],
                             op.i[4],
                             nkv,
                             kvh_i,
                             (const uint8_t*)op.p[3],
                             op.p[3] ? (int64_t)op.i[5] : INT64_MAX};
        const fa::Tile<HD> tile{kvh, l, lane};
        for (int64_t c0 = cs; c0 < ce; c0 += fa::CC) {
            const int rem = (int)(ce - c0);
            const int cn = std::min(fa::CC, rem);
            const int valid_w = tail_sub ? std::max(0, std::min(cn, rem - tail_sub)) : cn;
            fa::step<HD>(tile, qa, acc, c0, cn, valid_w);
        }
        fattn_store<HD>(op, c, it, l, acc, lane);
    }
}

// One wave per (token, head, 32 values): the chunks weighted by e^(m_s - M), divided by the total sum, optionally *
// sigma(gate), int8. op: p[2] partials, p[4] gate [nb][nh][hd], p[5] o float, p[6] int8, p[7] meta; i[0] nh, i[3]
// values per token in o.
template <FattnCfg Cfg>
__device__ __noinline__ void op_fattn_merge(const MegaOp& op, const Ctx& c) {
    constexpr int HD = Cfg.hd, NS = HD / 32;
    const float* part = (const float*)op.p[2];
    const int nh = op.i[0];
    const int64_t os = op.i[3];
    for (int64_t g = c.gw; g < (int64_t)c.nb * nh * NS; g += c.GW) {
        const int k = (int)(g % NS), h = (int)(g / NS % nh), b = (int)(g / NS / nh);
        const int64_t n_cells = c.pos + b + 1;
        const int ns = (int)((n_cells + fa_chunk(n_cells) - 1) / fa_chunk(n_cells));
        const float* src = part + ((int64_t)b * nh + h) * FA_SPL * (HD + 2);
        float M = -INFINITY;
        for (int s = 0; s < ns; s++) M = fmaxf(M, src[s * (HD + 2) + HD]);
        const int e = c.lane + 32 * k;
        float L = 0, a = 0;
        for (int s = 0; s < ns; s++) {
            const float w = __expf(src[s * (HD + 2) + HD] - M);
            L += w * src[s * (HD + 2) + HD + 1];
            a += w * src[s * (HD + 2) + e];
        }
        float ov = a / L;
        if constexpr (Cfg.gate) ov *= sigm(((const float*)op.p[4])[((int64_t)b * nh + h) * HD + e]);
        const int64_t i = b * os + (int64_t)h * HD + e;
        ((float*)op.p[5])[i] = ov;
        wave_q8(ov, i, (int8_t*)op.p[6], (Q8Meta*)op.p[7]);
    }
}

// Runs the step if it is a full-attention step; false for the other groups.
template <FattnCfg Cfg>
__device__ __forceinline__ bool dispatch_fattn(const MegaOp& op, const Ctx& c) {
    switch (op.kind) {
        case OP_FATTN_PREP:
            op_fattn_prep<Cfg>(op, c);
            return true;
        case OP_FATTN_SPLIT:
            op_fattn_split<Cfg>(op, c);
            return true;
        case OP_FATTN_MERGE:
            op_fattn_merge<Cfg>(op, c);
            return true;
        default:
            return false;
    }
}

static_assert(fa::THREADS == THREADS, "the tile needs the 16 waves of the megakernel");
static_assert(fa::Geo<256>::BYTES <= SM_FLOATS * 4 && fa::Geo<128>::BYTES <= SM_FLOATS * 4,
              "the tile must fit in sm, which must not grow");

}  // namespace
}  // namespace tona::gpu
