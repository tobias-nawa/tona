// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <cmath>

#include "backends/hip/runtime/inkling/kernels.h"
#include "backends/hip/runtime/inkling/kv8_dev.h"
#include "backends/hip/runtime/inkling/reduce_dev.h"
#include "base/env.h"

namespace tona::gpu::inkling {

namespace {

constexpr int kThreads = 256;
constexpr int kHeadDim = 128;  // two groups of 128 threads share the value sum
constexpr int kMaxRel = 32;
constexpr int kTile = 512;  // keys per step of the running softmax

struct Half4 {
    _Float16 x, y, z, w;
};

__device__ inline float4 load_f16x4(const _Float16* p) {
    const Half4 h = *reinterpret_cast<const Half4*>(p);
    return make_float4((float)h.x, (float)h.y, (float)h.z, (float)h.w);
}

// q . K of one key and the V value of dimension i of one key, from the F16 cache (with its ring) or the int8 one
__device__ inline float key_dot(const AttendRel& a, const float* q, int64_t p, int kvh) {
    float dot = 0;
    if (a.kv8) {
        const uint8_t* r8 = kv8_row(a, p);
        for (int e = 0; e < a.hd; e++) dot += q[e] * kv8_load1(r8, a, kvh, false, e);
        return dot;
    }
    const _Float16* k = a.K + (a.ring ? p % a.ring : p) * a.nkv * a.hd + (int64_t)kvh * a.hd;
    for (int e = 0; e < a.hd; e++) dot += q[e] * (float)k[e];
    return dot;
}

__device__ inline float value_at(const AttendRel& a, int64_t p, int kvh, int i) {
    if (a.kv8) return kv8_load1(kv8_row(a, p), a, kvh, true, i);
    return (float)a.V[(a.ring ? p % a.ring : p) * a.nkv * a.hd + (int64_t)kvh * a.hd + i];
}

// Block (h, t): query head h of token t. Keys in tiles of kTile with a running maximum and sum (the sink's zero logit
// starts them); version 1 has one block per (head, token), a split over the context comes with the speed work.
__global__ void k_attend_rel(AttendRel a) {
    __shared__ float rs[kMaxRel], part[kHeadDim], lg[kTile];
    const int h = blockIdx.x, tok = blockIdx.y, t = threadIdx.x;
    const int kvh = h / (a.nh / a.nkv);
    const int64_t pos = (a.pos_dev ? *a.pos_dev : a.pos0) + tok;
    const int64_t first = a.window ? max(pos - a.window + 1, (int64_t)0) : 0;
    const int64_t n = pos - first + 1;
    const float* q = a.q + ((int64_t)tok * a.nh + h) * a.hd;
    const float sink = a.sink[(int64_t)tok * a.nh + h];
    if (t < a.rel) rs[t] = a.r[((int64_t)tok * a.nh + h) * a.rel + t];
    __syncthreads();
    const float scale = 1.0f / sqrtf((float)a.hd);
    const int i = t % kHeadDim, g = t / kHeadDim;
    float m = 0.0f, l = 1.0f, acc = 0.0f;  // the sink: logit 0, no value
    for (int64_t j0 = 0; j0 < n; j0 += kTile) {
        const int cnt = (int)min((int64_t)kTile, n - j0);
        float tile_max = -INFINITY;
        for (int j = t; j < cnt; j += kThreads) {
            const int64_t p = first + j0 + j;
            const float dot = key_dot(a, q, p, kvh);
            const int64_t dist = pos - p;
            float bias = 0;
            if (dist < a.extent)
                for (int e = 0; e < a.rel; e++) bias += a.rel_bias[dist * a.rel + e] * rs[e];
            lg[j] = dot * scale + (bias - sink);
            tile_max = fmaxf(tile_max, lg[j]);
        }
        tile_max = block_max(tile_max);
        const float new_m = fmaxf(m, tile_max);
        const float corr = expf(m - new_m);
        float sum = 0;
        for (int j = t; j < cnt; j += kThreads) sum += (lg[j] = expf(lg[j] - new_m));
        l = l * corr + block_sum(sum);
        acc *= corr;
        for (int j = g; j < cnt; j += 2) {
            const int64_t p = first + j0 + j;
            acc += lg[j] * value_at(a, p, kvh, i);
        }
        m = new_m;
        __syncthreads();
    }
    if (g == 1) part[i] = acc;
    __syncthreads();
    if (g == 0) a.out[((int64_t)tok * a.nh + h) * a.hd + i] = (acc + part[i]) / l;
}

constexpr int kWaves = 16;     // waves of the wave kernel: one block of 512 threads per (head, token)
constexpr int kKeysAhead = 4;  // keys whose rows one wave loads before it uses them

// What one block of k_attend_wave works on: its query, the key range and the tile
struct WaveJob {
    int kvh, cnt;
    int64_t pos, first, j0, row;
    float4 q4;
    float sink, scale;
};

// The key row p of the job's KV head, four values per lane
__device__ float4 wave_key4(const AttendRel& a, const WaveJob& w, int64_t p, int lane) {
    return a.kv8 ? kv8_load4(kv8_row(a, p), a, w.kvh, false, 4 * lane)
                 : load_f16x4(a.K + (a.ring ? p % a.ring : p) * w.row + (int64_t)w.kvh * a.hd + 4 * lane);
}

// scale q.k plus the relative bias of the key jj of the tile, summed over the wave's lanes
__device__ float wave_key_logit(const AttendRel& a, const WaveJob& w, const float* rs, float4 k, int jj, int lane) {
    const int64_t dist = w.pos - (w.first + w.j0 + jj);
    float s = (w.q4.x * k.x + w.q4.y * k.y + w.q4.z * k.z + w.q4.w * k.w) * w.scale;
    if (lane < a.rel && dist < a.extent) s += a.rel_bias[dist * a.rel + lane] * rs[lane];
    for (int off = kWave / 2; off > 0; off /= 2) s += __shfl_xor(s, off, kWave);
    return s;
}

// The logits of the tile's keys, one key per wave and step; a wave's 32 lanes read the key's 128 floats (one coalesced
// 512 B load) and one reduction gives scale q.k and the bias together
__device__ void wave_logits(const AttendRel& a, const WaveJob& w, const float* rs, float* lg) {
    const int wave = threadIdx.x / kWave, lane = threadIdx.x % kWave;
    for (int j = wave; j < w.cnt; j += kKeysAhead * kWaves) {
        float4 kk[kKeysAhead];
#pragma unroll
        for (int u = 0; u < kKeysAhead; u++)
            if (j + u * kWaves < w.cnt) kk[u] = wave_key4(a, w, w.first + w.j0 + j + u * kWaves, lane);
#pragma unroll
        for (int u = 0; u < kKeysAhead; u++) {
            const int jj = j + u * kWaves;
            if (jj >= w.cnt) break;
            const float s = wave_key_logit(a, w, rs, kk[u], jj, lane);
            if (lane == 0) lg[jj] = s - w.sink;
        }
    }
}

// Running softmax state of a block: maximum and sum (the sink's zero logit starts them)
struct Running {
    float m = 0.0f, l = 1.0f, acc = 0.0f;
};

// The tile's logits in lg become weights; the block's running maximum, sum and value sum take them in
__device__ void wave_accumulate(const AttendRel& a, const WaveJob& w, float* lg, Running& r) {
    const int t = threadIdx.x, i = t % kHeadDim, g = t / kHeadDim;
    float tile_max = -INFINITY;
    for (int j = t; j < w.cnt; j += blockDim.x) tile_max = fmaxf(tile_max, lg[j]);
    tile_max = block_max(tile_max);
    const float new_m = fmaxf(r.m, tile_max);
    const float corr = expf(r.m - new_m);
    float sum = 0;
    for (int j = t; j < w.cnt; j += blockDim.x) sum += (lg[j] = expf(lg[j] - new_m));
    r.l = r.l * corr + block_sum(sum);
    r.acc *= corr;
    for (int j = g; j < w.cnt; j += 4) {
        const int64_t p = w.first + w.j0 + j;
        r.acc += lg[j] * (a.kv8 ? kv8_load1(kv8_row(a, p), a, w.kvh, true, i)
                                : (float)a.V[(a.ring ? p % a.ring : p) * w.row + (int64_t)w.kvh * a.hd + i]);
    }
    r.m = new_m;
}

// The same attention as k_attend_rel with the logits computed by waves: the thread-per-key kernel read 32 different
// rows per load instruction. head_dim 128 only.
__global__ void __launch_bounds__(kWaves* kWave) k_attend_wave(AttendRel a) {
    __shared__ float rs[kMaxRel], part[4 * kHeadDim], lg[kTile];
    const int h = blockIdx.x, tok = blockIdx.y, t = threadIdx.x;
    WaveJob w{};
    w.kvh = h / (a.nh / a.nkv);
    w.pos = (a.pos_dev ? *a.pos_dev : a.pos0) + tok;
    w.first = a.window ? max(w.pos - a.window + 1, (int64_t)0) : 0;
    w.row = (int64_t)a.nkv * a.hd;
    w.q4 = reinterpret_cast<const float4*>(a.q + ((int64_t)tok * a.nh + h) * a.hd)[t % kWave];
    w.sink = a.sink[(int64_t)tok * a.nh + h];
    w.scale = 1.0f / sqrtf((float)a.hd);
    if (t < a.rel) rs[t] = a.r[((int64_t)tok * a.nh + h) * a.rel + t];
    __syncthreads();
    const int64_t n = w.pos - w.first + 1;
    Running run;
    for (w.j0 = 0; w.j0 < n; w.j0 += kTile) {
        w.cnt = (int)min((int64_t)kTile, n - w.j0);
        wave_logits(a, w, rs, lg);
        __syncthreads();
        wave_accumulate(a, w, lg, run);
        __syncthreads();
    }
    const int i = t % kHeadDim, g = t / kHeadDim;
    part[g * kHeadDim + i] = run.acc;
    __syncthreads();
    if (g == 0)
        a.out[((int64_t)tok * a.nh + h) * a.hd + i] =
            (part[i] + part[kHeadDim + i] + part[2 * kHeadDim + i] + part[3 * kHeadDim + i]) / run.l;
}

constexpr int kGqaGroup = 3;
constexpr int kGqaWaves = 8;
constexpr int kGqaThreads = kGqaWaves * kWave;
constexpr int kGqaTile = 256;

struct GqaJob {
    int kvh, cnt;
    int64_t pos, first, j0, row;
    float4 q4[kGqaGroup];
    float sink[kGqaGroup], scale;
};

template <tona::kv8::RowFormat F>
__device__ void gqa_logits(const AttendRel& a, const GqaJob& w, const float (&rs)[kGqaGroup][kMaxRel],
                           float (&lg)[kGqaGroup][kGqaTile]) {
    const int wave = threadIdx.x / kWave, lane = threadIdx.x % kWave;
    for (int j = wave; j < w.cnt; j += kGqaWaves) {
        const int64_t p = w.first + w.j0 + j;
        const float4 kk =
            a.kv8 ? kv8_load4_f<F>(kv8_row_f<F>(a, p), a, w.kvh, false, 4 * lane)
                  : load_f16x4(a.K + (a.ring ? p % a.ring : p) * w.row + (int64_t)w.kvh * kHeadDim + 4 * lane);
        const int64_t dist = w.pos - p;
        const float rb = (lane < a.rel && dist < a.extent) ? a.rel_bias[dist * a.rel + lane] : 0.0f;
#pragma unroll
        for (int g = 0; g < kGqaGroup; g++) {
            float s = (w.q4[g].x * kk.x + w.q4[g].y * kk.y + w.q4[g].z * kk.z + w.q4[g].w * kk.w) * w.scale;
            if (lane < a.rel) s += rb * rs[g][lane];
            for (int off = kWave / 2; off > 0; off /= 2) s += __shfl_xor(s, off, kWave);
            if (lane == 0) lg[g][j] = s - w.sink[g];
        }
    }
}

template <tona::kv8::RowFormat F>
__device__ void gqa_accum(const AttendRel& a, const GqaJob& w, float (&lg)[kGqaGroup][kGqaTile], float (&m)[kGqaGroup],
                          float (&l)[kGqaGroup], float (&acc)[kGqaGroup]) {
    const int t = threadIdx.x, i = t % kHeadDim, half = t / kHeadDim;
    float tm[kGqaGroup] = {-INFINITY, -INFINITY, -INFINITY};
#pragma unroll
    for (int g = 0; g < kGqaGroup; g++)
        for (int j = t; j < w.cnt; j += kGqaThreads) tm[g] = fmaxf(tm[g], lg[g][j]);
    block_max3(tm);
    float sum[kGqaGroup] = {}, corr[kGqaGroup];
#pragma unroll
    for (int g = 0; g < kGqaGroup; g++) {
        const float nm = fmaxf(m[g], tm[g]);
        corr[g] = m[g] == -INFINITY ? 0.0f : expf(m[g] - nm);
        for (int j = t; j < w.cnt; j += kGqaThreads) sum[g] += (lg[g][j] = expf(lg[g][j] - nm));
        m[g] = nm;
    }
    block_sum3(sum);
#pragma unroll
    for (int g = 0; g < kGqaGroup; g++) {
        l[g] = l[g] * corr[g] + sum[g];
        acc[g] *= corr[g];
    }
    for (int j = half; j < w.cnt; j += 2) {
        const int64_t p = w.first + w.j0 + j;
        const float v = a.kv8 ? kv8_load1_f<F>(kv8_row_f<F>(a, p), a, w.kvh, true, i)
                              : (float)a.V[(a.ring ? p % a.ring : p) * w.row + (int64_t)w.kvh * kHeadDim + i];
#pragma unroll
        for (int g = 0; g < kGqaGroup; g++) acc[g] += lg[g][j] * v;
    }
}

// Grouped-head split-K decode/verify attention: 1 KV head loads K and V once for all 3 Q heads; split over context.
template <tona::kv8::RowFormat F>
__global__ void __launch_bounds__(kGqaThreads) k_attend_gqa_split(AttendRel a, int splits) {
    __shared__ float rs[kGqaGroup][kMaxRel], lg[kGqaGroup][kGqaTile], part[kGqaGroup][kHeadDim];
    const int kvh = blockIdx.x, sp = blockIdx.y, tok = blockIdx.z, t = threadIdx.x;
    const int64_t pos = (a.pos_dev ? *a.pos_dev : a.pos0) + tok;
    const int64_t first = a.window ? max(pos - a.window + 1, (int64_t)0) : 0;
    const int64_t n = pos - first + 1;
    const int64_t per = (n + splits - 1) / splits;
    const int64_t jb = (int64_t)sp * per, je = min(n, jb + per);
    const int stride = kHeadDim + 2;
    if (jb >= je) {
        if (t < kGqaGroup) {
            float* dst = a.scratch + (((int64_t)tok * a.nh + kvh * kGqaGroup + t) * splits + sp) * stride;
            dst[0] = -INFINITY, dst[1] = 0.0f;
        }
        return;
    }
    GqaJob w{};
    w.kvh = kvh, w.pos = pos, w.first = first, w.row = (int64_t)a.nkv * kHeadDim;
    w.scale = 1.0f / sqrtf((float)kHeadDim);
    for (int g = 0; g < kGqaGroup; g++) {
        const int64_t th = (int64_t)tok * a.nh + kvh * kGqaGroup + g;
        w.q4[g] = reinterpret_cast<const float4*>(a.q + th * kHeadDim)[t % kWave];
        w.sink[g] = a.sink[th];
        if (t < a.rel) rs[g][t] = a.r[th * a.rel + t];
    }
    __syncthreads();
    float m[kGqaGroup] = {-INFINITY, -INFINITY, -INFINITY}, l[kGqaGroup] = {}, acc[kGqaGroup] = {};
    for (w.j0 = jb; w.j0 < je; w.j0 += kGqaTile) {
        w.cnt = (int)min((int64_t)kGqaTile, je - w.j0);
        gqa_logits<F>(a, w, rs, lg);
        __syncthreads();
        gqa_accum<F>(a, w, lg, m, l, acc);
        __syncthreads();
    }
    const int i = t % kHeadDim, half = t / kHeadDim;
    if (half == 1)
        for (int g = 0; g < kGqaGroup; g++) part[g][i] = acc[g];
    __syncthreads();
    if (half == 0) {
        for (int g = 0; g < kGqaGroup; g++) {
            float* dst = a.scratch + (((int64_t)tok * a.nh + kvh * kGqaGroup + g) * splits + sp) * stride;
            if (i == 0) dst[0] = m[g], dst[1] = l[g];
            dst[2 + i] = acc[g] + part[g][i];
        }
    }
}

__global__ void __launch_bounds__(kHeadDim) k_attend_gqa_reduce(AttendRel a, int splits) {
    const int h = blockIdx.x, tok = blockIdx.y, i = threadIdx.x, stride = kHeadDim + 2;
    const float* base = a.scratch + ((int64_t)tok * a.nh + h) * splits * stride;
    float mx = 0.0f;  // sink has logit 0, value 0
    for (int sp = 0; sp < splits; sp++) mx = fmaxf(mx, base[(int64_t)sp * stride]);
    float l = expf(-mx), acc = 0.0f;
    for (int sp = 0; sp < splits; sp++) {
        const float* src = base + (int64_t)sp * stride;
        const float sm = src[0], sl = src[1];
        if (sl <= 0.0f) continue;
        const float c = expf(sm - mx);
        l += sl * c;
        acc += src[2 + i] * c;
    }
    a.out[((int64_t)tok * a.nh + h) * kHeadDim + i] = acc / l;
}

bool attend_split_k(const AttendRel& a, hipStream_t s) {
    static const bool verify_wmma = tona::env::integer("TONA_INKLING_VERIFY_WMMA", 1) != 0;
    if (verify_wmma && attend_verify_wmma_supported(a)) {
        const int splits = (a.window > 0 && a.window <= 1024) ? 4 : 8;
        attend_verify_wmma_split(a, splits, s);
        hipLaunchKernelGGL(k_attend_gqa_reduce, dim3(a.nh, a.tokens), dim3(kHeadDim), 0, s, a, splits);
        return true;
    }
    if (a.tokens <= 8 && a.scratch && a.nh == kGqaGroup * a.nkv && a.hd == kHeadDim && a.rel <= kMaxRel) {
        const int sp = a.splits > 0 ? a.splits : kAttnSplits;
        dispatch_row_format(a.kv8_fmt, [&](auto fc) {
            hipLaunchKernelGGL((k_attend_gqa_split<fc.value>), dim3(a.nkv, sp, a.tokens), dim3(kGqaThreads), 0, s, a,
                               sp);
        });
        hipLaunchKernelGGL(k_attend_gqa_reduce, dim3(a.nh, a.tokens), dim3(kHeadDim), 0, s, a, sp);
        return true;
    }
    return false;
}

}  // namespace

void attend_rel(const AttendRel& a, hipStream_t s) {
    static const int mode =
        (int)tona::env::integer("TONA_INKLING_ATTN", 3);  // 0: basic, 1: wave, 2: tiled, 3: + decode/verify split-K
    if (mode >= 2 && attend_tile_supported(a)) return attend_tile(a, s);
    if (mode >= 3 && attend_split_k(a, s)) return;
    if (mode != 0 && a.hd == kHeadDim && a.rel <= kMaxRel) {
        hipLaunchKernelGGL(k_attend_wave, dim3(a.nh, a.tokens), dim3(kWaves * kWave), 0, s, a);
        return;
    }
    hipLaunchKernelGGL(k_attend_rel, dim3(a.nh, a.tokens), dim3(kThreads), 0, s, a);
}

}  // namespace tona::gpu::inkling
