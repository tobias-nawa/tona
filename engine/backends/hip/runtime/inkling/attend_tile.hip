// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Query-tiled attention for the prompt chunks and verify passes of Inkling-2-Mini: one block takes 8 consecutive
// tokens and the 3 query heads of one KV head (24 rows), loads the keys and values in tiles of 32 into the LDS once and
// uses each tile for all 24 rows. The one-block-per-(head, token) kernels re-read the whole key range from the L2 for
// every query: at 4,000 tokens of context that was half of the prefill time. Same arithmetic per logit as k_attend_rel
// (the dot and the bias sum in the same order); only the running softmax is split in tiles of 32 instead of 512.
// Requires 24 query heads over 8 KV heads, head dim 128, 16 bias terms.
#include <algorithm>
#include <cmath>

#include "backends/hip/kernels/fattn_wave.h"
#include "backends/hip/runtime/inkling/kernels.h"
#include "backends/hip/runtime/inkling/kv8_dev.h"
#include "backends/hip/runtime/inkling/reduce_dev.h"
#include "base/env.h"

namespace tona::gpu::inkling {

namespace {

constexpr int kTq = 8;                 // tokens per block
constexpr int kGroup = 3;              // query heads per KV head
constexpr int kRows = kTq * kGroup;    // rows of the tile: (token, head of the group)
constexpr int kKeys = 32;              // keys per tile: one per lane
constexpr int kD = 128;                // head dimension
constexpr int kKStride = kD + 4;       // row stride of the K tile in the LDS: float4 reads without bank conflicts
constexpr int kRel = 16;               // bias terms
constexpr int kThreads = 256;          // 8 waves
constexpr int kPerWave = kRows / 8;    // rows scored by one wave
constexpr int kPerThread = kRows / 2;  // rows summed by one thread (two groups of 128 threads, one per dimension)

struct TileShared {
    float q[kRows][kD];
    union {
        float k[kKeys][kKStride];
        float v[kKeys][kD];
    } kv;
    float p[kRows][kKeys], r[kRows][kRel], corr[kRows], l[kRows];
};

// The position range of the block and its first token
struct TileJob {
    int kvh, tok0, ntok;
    int64_t base, key_lo, key_hi;
};

__device__ TileJob make_job(const AttendRel& a) {
    TileJob j{};
    j.kvh = blockIdx.x, j.tok0 = blockIdx.y * kTq;
    j.ntok = min(kTq, a.tokens - j.tok0);
    j.base = a.pos_dev ? *a.pos_dev : a.pos0;
    const int64_t first = j.base + j.tok0;
    j.key_lo = a.window ? max(first - a.window + 1, (int64_t)0) : 0;
    j.key_hi = first + j.ntok - 1;
    return j;
}

__device__ void load_queries(const AttendRel& a, const TileJob& j, TileShared& s) {
    for (int idx = threadIdx.x; idx < kRows * kD; idx += kThreads) {
        const int r = idx / kD, tok = j.tok0 + r / kGroup, h = j.kvh * kGroup + r % kGroup;
        s.q[r][idx % kD] = tok < a.tokens ? a.q[((int64_t)tok * a.nh + h) * kD + idx % kD] : 0.0f;
    }
    for (int idx = threadIdx.x; idx < kRows * kRel; idx += kThreads) {
        const int r = idx / kRel, tok = j.tok0 + r / kGroup, h = j.kvh * kGroup + r % kGroup;
        s.r[r][idx % kRel] = tok < a.tokens ? a.r[((int64_t)tok * a.nh + h) * kRel + idx % kRel] : 0.0f;
    }
}

struct Half4 {
    _Float16 x, y, z, w;
};

__device__ inline float4 load_f16x4(const _Float16* p) {
    const Half4 h = *reinterpret_cast<const Half4*>(p);
    return make_float4((float)h.x, (float)h.y, (float)h.z, (float)h.w);
}

// The keys k0 .. k0 + 31 into the shared kv tile (zeros beyond the last key of the block)
__device__ void load_keys(const AttendRel& a, const TileJob& j, int64_t k0, TileShared& s) {
    for (int idx = threadIdx.x; idx < kKeys * (kD / 4); idx += kThreads) {
        const int key = idx / (kD / 4), d4 = idx % (kD / 4);
        const int64_t pk = k0 + key;
        float4 kk = make_float4(0, 0, 0, 0);
        if (pk <= j.key_hi) {
            const int64_t cell = a.ring ? pk % a.ring : pk;
            const int64_t at = cell * a.nkv * kD + (int64_t)j.kvh * kD + 4 * d4;
            kk = a.kv8 ? kv8_load4(kv8_row(a, pk), a, j.kvh, false, 4 * d4) : load_f16x4(a.K + at);
        }
        *reinterpret_cast<float4*>(&s.kv.k[key][4 * d4]) = kk;
    }
}

// The values k0 .. k0 + 31 into the same shared kv tile (after scoring finishes with k)
__device__ void load_values(const AttendRel& a, const TileJob& j, int64_t k0, TileShared& s) {
    for (int idx = threadIdx.x; idx < kKeys * (kD / 4); idx += kThreads) {
        const int key = idx / (kD / 4), d4 = idx % (kD / 4);
        const int64_t pk = k0 + key;
        float4 vv = make_float4(0, 0, 0, 0);
        if (pk <= j.key_hi) {
            const int64_t cell = a.ring ? pk % a.ring : pk;
            const int64_t at = cell * a.nkv * kD + (int64_t)j.kvh * kD + 4 * d4;
            vv = a.kv8 ? kv8_load4(kv8_row(a, pk), a, j.kvh, true, 4 * d4) : load_f16x4(a.V + at);
        }
        *reinterpret_cast<float4*>(&s.kv.v[key][4 * d4]) = vv;
    }
}

// Logit of row rr with the key of this lane: scale q.k + (bias - sink), -inf where the key is not visible
__device__ float tile_logit(const AttendRel& a, const TileJob& j, const TileShared& s, int rr, int64_t pk, float sink) {
    const int tok = j.tok0 + rr / kGroup;
    const int64_t pos = j.base + tok;
    const int64_t first = a.window ? max(pos - a.window + 1, (int64_t)0) : 0;
    if (tok >= a.tokens || pk > pos || pk < first) return -INFINITY;
    float dot = 0;
    const float4* q4 = reinterpret_cast<const float4*>(s.q[rr]);
    const float4* k4 = reinterpret_cast<const float4*>(s.kv.k[threadIdx.x % kWave]);
#pragma unroll 8
    for (int e = 0; e < kD / 4; e++) {
        const float4 qq = q4[e], kk = k4[e];
        dot += qq.x * kk.x, dot += qq.y * kk.y, dot += qq.z * kk.z, dot += qq.w * kk.w;
    }
    float bias = 0;
    const int64_t dist = pos - pk;
    if (dist < a.extent) {
        const float4* rb4 = reinterpret_cast<const float4*>(a.rel_bias + dist * kRel);
        const float4* r4 = reinterpret_cast<const float4*>(s.r[rr]);
#pragma unroll
        for (int e = 0; e < kRel / 4; e++) {
            const float4 b = rb4[e], r = r4[e];
            bias += b.x * r.x + b.y * r.y + b.z * r.z + b.w * r.w;
        }
    }
    return dot * (1.0f / sqrtf((float)kD)) + (bias - sink);
}

// Running state of one row, kept by the lanes of the wave that scores it
struct RowState {
    float m = 0.0f, l = 1.0f;  // the sink's zero logit starts them
};

// The wave scores its rows for the tile: weights into s.p, the rescale factor of the old sums into s.corr
__device__ void score_rows(const AttendRel& a, const TileJob& j, TileShared& s, int64_t k0,
                           const float (&sink)[kPerWave], RowState (&st)[kPerWave]) {
    const int wave = threadIdx.x / kWave, lane = threadIdx.x % kWave;
    for (int w = 0; w < kPerWave; w++) {
        const int rr = wave + 8 * w;
        const float lg = tile_logit(a, j, s, rr, k0 + lane, sink[w]);
        float mx = lg;
        for (int off = kWave / 2; off > 0; off /= 2) mx = fmaxf(mx, __shfl_xor(mx, off, kWave));
        const float new_m = fmaxf(st[w].m, mx), corr = expf(st[w].m - new_m);
        const float p = lg == -INFINITY ? 0.0f : expf(lg - new_m);
        float sum = p;
        for (int off = kWave / 2; off > 0; off /= 2) sum += __shfl_xor(sum, off, kWave);
        st[w].l = st[w].l * corr + sum, st[w].m = new_m;
        s.p[rr][lane] = p;
        if (lane == 0) s.corr[rr] = corr;
    }
}

__global__ void __launch_bounds__(kThreads) k_attend_tile(AttendRel a) {
    __shared__ __attribute__((aligned(16))) TileShared s;
    const TileJob j = make_job(a);
    const int wave = threadIdx.x / kWave, i = threadIdx.x % kD, g = threadIdx.x / kD;
    load_queries(a, j, s);
    float sink[kPerWave];
    RowState st[kPerWave];
    for (int w = 0; w < kPerWave; w++) {
        const int rr = wave + 8 * w, tok = j.tok0 + rr / kGroup;
        sink[w] = tok < a.tokens ? a.sink[(int64_t)tok * a.nh + j.kvh * kGroup + rr % kGroup] : 0.0f;
    }
    float acc[kPerThread] = {};
    __syncthreads();
    for (int64_t k0 = j.key_lo; k0 <= j.key_hi; k0 += kKeys) {
        load_keys(a, j, k0, s);
        __syncthreads();
        score_rows(a, j, s, k0, sink, st);
        __syncthreads();
        load_values(a, j, k0, s);
        __syncthreads();
        for (int k = 0; k < kPerThread; k++) {
            const int rr = g * kPerThread + k;
            float v = acc[k] * s.corr[rr];
            for (int key = 0; key < kKeys; key++) v += s.p[rr][key] * s.kv.v[key][i];
            acc[k] = v;
        }
        __syncthreads();
    }
    if (threadIdx.x % kWave == 0)
        for (int w = 0; w < kPerWave; w++) s.l[wave + 8 * w] = st[w].l;
    __syncthreads();
    for (int k = 0; k < kPerThread; k++) {
        const int rr = g * kPerThread + k, tok = j.tok0 + rr / kGroup;
        if (tok < a.tokens) a.out[((int64_t)tok * a.nh + j.kvh * kGroup + rr % kGroup) * kD + i] = acc[k] / s.l[rr];
    }
}

// WMMA relative-bias attention for Inkling-2-Mini prefill: 8 waves (256 threads) per block, each wave owns 5 tokens x
// 3 query heads = 15 rows (40 tokens/block sharing one LDS staging of 64 FP16 KV cells). Q*K^T and P*V run on WMMA;
// the 16-dim relative bias dot and attention sink (m = 0, l = 1) stay in FP32 registers.
constexpr int kWmmaWaves = 8;
constexpr int kWmmaToksPerWave = 5;
constexpr int kWmmaBlockToks = kWmmaWaves * kWmmaToksPerWave;  // 40 tokens/block
constexpr int kWmmaCcb = 64;

template <int THREADS, tona::kv8::RowFormat F>
__device__ __forceinline__ void stage_inkling_kv(const AttendRel& a, int kvh, int64_t k_hi, _Float16* Ks, _Float16* Vt,
                                                 int64_t c0) {
    using Geo = tona::gpu::fw::Geo<kD, kWmmaCcb>;
    constexpr int GROUPS = kD / 8, ITEMS = kWmmaCcb * GROUPS;
#pragma unroll
    for (int i = 0; i < ITEMS / THREADS; i++) {
        const int it = (int)threadIdx.x + i * THREADS;
        const int cc = it % kWmmaCcb, gq = it / kWmmaCcb;
        const int64_t pk = c0 + cc;
        tona::gpu::fa::half8 kh8 = {}, vh8 = {};
        if (pk <= k_hi) {
            if (a.kv8) {
                const uint8_t* r8 = kv8_row_f<F>(a, pk);
                kh8 = kv8_load8_f16_f<F>(r8, a, kvh, false, gq * 8);
                vh8 = kv8_load8_f16_f<F>(r8, a, kvh, true, gq * 8);
            } else {
                const int64_t cell = a.ring ? pk % a.ring : pk;
                const int64_t at = (cell * a.nkv + kvh) * kD + gq * 8;
                kh8 = *reinterpret_cast<const tona::gpu::fa::half8*>(a.K + at);
                vh8 = *reinterpret_cast<const tona::gpu::fa::half8*>(a.V + at);
            }
        }
        *reinterpret_cast<tona::gpu::fa::half8*>(&Ks[cc * Geo::LQ + gq * 8]) = kh8;
#pragma unroll
        for (int j = 0; j < 8; j++) Vt[(gq * 8 + j) * Geo::VS + cc] = vh8[j];
    }
}

struct InkRowCtx {
    int64_t row_pos, row_lo;
    float sink;
    float4 r4[4];
    bool row_ok;
};

struct InkQPair {
#ifdef TONA_HIP_RDNA3
    tona::gpu::wmma_half16 hi[kD / 16], lo[kD / 16];
#else
    tona::gpu::fa::half8 hi[kD / 16], lo[kD / 16];
#endif
};

__device__ __forceinline__ void load_q_pair(InkQPair& qp, const float* qr, float scale, int lane) {
#ifdef TONA_HIP_RDNA3
    (void)lane;
#pragma unroll
    for (int i = 0; i < kD / 16; i++)
#pragma unroll
        for (int j = 0; j < 16; j++) {
            const float v = qr ? qr[16 * i + j] * scale : 0.0f;
            const _Float16 hi = (_Float16)v;
            qp.hi[i][j] = hi;
            qp.lo[i][j] = (_Float16)(v - (float)hi);
        }
#else
    const int kh = (lane >> 4) * 8;
#pragma unroll
    for (int i = 0; i < kD / 16; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const float v = qr ? qr[16 * i + kh + j] * scale : 0.0f;
            const _Float16 hi = (_Float16)v;
            qp.hi[i][j] = hi;
            qp.lo[i][j] = (_Float16)(v - (float)hi);
        }
#endif
}

struct InkProbPair {
    tona::gpu::fa::half8 hi, lo;
    float al;
};

__device__ __forceinline__ InkProbPair inkling_softmax_step(tona::gpu::fa::float8 v, const AttendRel& a,
                                                            const InkRowCtx& rc, int64_t cb,
                                                            tona::gpu::fw::State<kD>& s) {
    const int kh = ((int)threadIdx.x & 16) >> 1;
    float mx = -INFINITY;
#pragma unroll
    for (int e = 0; e < 8; e++) {
        const int64_t pk = cb + kh + e;
        if (!rc.row_ok || pk > rc.row_pos || pk < rc.row_lo) {
            v[e] = -INFINITY;
        } else {
            const int64_t dist = rc.row_pos - pk;
            float bias = 0.0f;
            if (dist < a.extent) {
                const float4* const rb4 = reinterpret_cast<const float4*>(a.rel_bias + dist * kRel);
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    const float4 b = rb4[q], r = rc.r4[q];
                    bias += b.x * r.x + b.y * r.y + b.z * r.z + b.w * r.w;
                }
            }
            v[e] += bias - rc.sink;
        }
        mx = fmaxf(mx, v[e]);
    }
    mx = fmaxf(s.m, fmaxf(mx, tona::gpu::fw::xor16(mx)));
    tona::gpu::fa::float8 p;
#pragma unroll
    for (int e = 0; e < 8; e++) p[e] = v[e] > -INFINITY ? expf(v[e] - mx) : 0.0f;
    tona::gpu::fa::float8 t, u, w;
#pragma unroll
    for (int e = 0; e < 8; e++) t[e] = p[e] + tona::gpu::fw::xor16(p[e]);
#pragma unroll
    for (int e = 0; e < 8; e++) u[e] = t[e] + t[e ^ 4];
#pragma unroll
    for (int e = 0; e < 8; e++) w[e] = u[e] + u[e ^ 2];
    const float sum = w[0] + w[1];
    InkProbPair out{};
    out.al = expf(s.m - mx);
    s.m = mx, s.l = s.l * out.al + sum;
#pragma unroll
    for (int e = 0; e < 8; e++) {
        const _Float16 hi = (_Float16)p[e];
        out.hi[e] = hi;
        out.lo[e] = (_Float16)(p[e] - (float)hi);
    }
    return out;
}

__device__ __forceinline__ InkRowCtx load_ink_row_ctx(const AttendRel& a, int tok, int h, int r16, int64_t base) {
    InkRowCtx rc{};
    rc.row_ok = (r16 < kWmmaToksPerWave * kGroup) && (tok < a.tokens);
    rc.row_pos = base + tok;
    rc.row_lo = a.window ? max(rc.row_pos - a.window + 1, (int64_t)0) : 0;
    if (rc.row_ok) {
        rc.sink = a.sink[(int64_t)tok * a.nh + h];
        const float4* const rp = reinterpret_cast<const float4*>(a.r + ((int64_t)tok * a.nh + h) * kRel);
#pragma unroll
        for (int q = 0; q < 4; q++) rc.r4[q] = rp[q];
    }
    return rc;
}

}  // namespace
}  // namespace tona::gpu::inkling

#include "backends/hip/runtime/inkling/attend_verify_wmma.h"

namespace tona::gpu::inkling {
namespace {

// spill-limit: inkling::k_attend_wmma vgpr=137 sgpr=0 scratch=416: the Ozaki split doubles the live WMMA fragments
template <bool kOzaki, tona::kv8::RowFormat F>
__global__ void __launch_bounds__(kWmmaWaves * 32) k_attend_wmma(AttendRel a) {
    using Geo = tona::gpu::fw::Geo<kD, kWmmaCcb>;
    __shared__ __attribute__((aligned(16))) _Float16 sm[Geo::BYTES / 2];
    _Float16* const Ks = sm;
    _Float16* const Vt = sm + kWmmaCcb * Geo::LQ;
    const int kvh = (int)blockIdx.x, tb = (int)blockIdx.y * kWmmaBlockToks;
    const int lane = (int)threadIdx.x & 31, wave = (int)threadIdx.x >> 5;
    const int r16 = lane & 15, kh = (lane >> 4) * 8;
    const int t0 = tb + wave * kWmmaToksPerWave;
    const int tok = t0 + r16 / kGroup, h = kvh * kGroup + r16 % kGroup;
    const int64_t base = a.pos_dev ? *a.pos_dev : a.pos0;
    const InkRowCtx rc = load_ink_row_ctx(a, tok, h, r16, base);

    InkQPair qp{};
    const float* const qr = rc.row_ok ? a.q + ((int64_t)tok * a.nh + h) * kD : nullptr;
    load_q_pair(qp, qr, rsqrtf((float)kD), lane);
    tona::gpu::fw::State<kD> s{};
    s.m = 0.0f, s.l = 1.0f;  // attention sink's zero logit starts softmax

    const int ntok = min(kWmmaBlockToks, a.tokens - tb);
    const int64_t blk_first = base + tb;
    const int64_t key_lo = a.window ? max(blk_first - a.window + 1, (int64_t)0) : 0;
    const int64_t key_hi = blk_first + ntok - 1;
    const int64_t wave_lo = a.window ? max(base + t0 - a.window + 1, (int64_t)0) : 0;
    const int64_t wave_hi = t0 < a.tokens ? base + min(t0 + kWmmaToksPerWave, a.tokens) - 1 : -1;

    for (int64_t c0 = key_lo; c0 <= key_hi; c0 += kWmmaCcb) {
        __syncthreads();
        stage_inkling_kv<kWmmaWaves * 32, F>(a, kvh, key_hi, Ks, Vt, c0);
        __syncthreads();
#pragma unroll
        for (int sub = 0; sub < kWmmaCcb / 16; sub++) {
            const int64_t cb = c0 + sub * 16;
            if (cb > key_hi || cb > wave_hi || cb + 15 < wave_lo) continue;
            const InkProbPair pp = inkling_softmax_step(scores_ccb<kWmmaCcb, kOzaki>(qp, Ks, sub, lane), a, rc, cb, s);
            accumulate_ccb<kWmmaCcb, kOzaki>(s, Vt, sub, pp, lane);
        }
    }
    if (!rc.row_ok) return;
    float* const out = a.out + ((int64_t)tok * a.nh + h) * kD;
    const float inv_l = 1.0f / s.l;
#pragma unroll
    for (int d = 0; d < kD / 16; d++)
#pragma unroll
        for (int e = 0; e < 8; e++) out[16 * d + tona::gpu::wmma_row(kh, e)] = s.acc[d][e] * inv_l;
}

}  // namespace

bool attend_tile_supported(const AttendRel& a) {
    return a.nh == kGroup * a.nkv && a.hd == kD && a.rel == kRel && a.tokens > 8;
}

bool attend_verify_wmma_supported(const AttendRel& a) {
    return a.nh == kGroup * a.nkv && a.hd == kD && a.rel == kRel && a.tokens >= 2 && a.tokens <= 8 && a.scratch;
}

void attend_tile(const AttendRel& a, hipStream_t s) {
    static const bool legacy = tona::env::flag("TONA_INKLING_ATTN_LEGACY");
    static const bool fp16 = tona::env::integer("TONA_INKLING_WMMA_FP16", 0) != 0;
    if (!legacy) {
        const unsigned grid_y = (unsigned)((a.tokens + kWmmaBlockToks - 1) / kWmmaBlockToks);
        dispatch_row_format(a.kv8_fmt, [&](auto fc) {
            constexpr tona::kv8::RowFormat F = fc.value;
            if (fp16)
                hipLaunchKernelGGL((k_attend_wmma<false, F>), dim3((unsigned)a.nkv, grid_y), dim3(kWmmaWaves * 32), 0,
                                   s, a);
            else
                hipLaunchKernelGGL((k_attend_wmma<true, F>), dim3((unsigned)a.nkv, grid_y), dim3(kWmmaWaves * 32), 0, s,
                                   a);
        });
        return;
    }
    hipLaunchKernelGGL(k_attend_tile, dim3(a.nkv, (a.tokens + kTq - 1) / kTq), dim3(kThreads), 0, s, a);
}

void attend_verify_wmma_split(const AttendRel& a, int splits, hipStream_t s) {
    static const bool fp16 = tona::env::integer("TONA_INKLING_WMMA_FP16", 0) != 0;
    const unsigned groups = (unsigned)((a.tokens + kVerifyToks - 1) / kVerifyToks);
    dispatch_row_format(a.kv8_fmt, [&](auto fc) {
        constexpr tona::kv8::RowFormat F = fc.value;
        if (fp16)
            hipLaunchKernelGGL((k_attend_wmma_split<false, F>), dim3((unsigned)a.nkv, (unsigned)splits, groups),
                               dim3(kVerifyWaves * 32), 0, s, a, splits);
        else
            hipLaunchKernelGGL((k_attend_wmma_split<true, F>), dim3((unsigned)a.nkv, (unsigned)splits, groups),
                               dim3(kVerifyWaves * 32), 0, s, a, splits);
    });
}

}  // namespace tona::gpu::inkling
