#include <cmath>

#include "backends/hip/runtime/inkling/kernels.h"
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
            const _Float16* k = a.K + (a.ring ? p % a.ring : p) * a.nkv * a.hd + (int64_t)kvh * a.hd;
            float dot = 0;
            for (int e = 0; e < a.hd; e++) dot += q[e] * (float)k[e];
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
            acc += lg[j] * (float)a.V[(a.ring ? p % a.ring : p) * a.nkv * a.hd + (int64_t)kvh * a.hd + i];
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

// The logits of the tile's keys, one key per wave and step; a wave's 32 lanes read the key's 128 floats (one coalesced
// 512 B load) and one reduction gives scale q.k and the bias together
__device__ void wave_logits(const AttendRel& a, const WaveJob& w, const float* rs, float* lg) {
    const int wave = threadIdx.x / kWave, lane = threadIdx.x % kWave;
    for (int j = wave; j < w.cnt; j += kKeysAhead * kWaves) {
        float4 kk[kKeysAhead];
#pragma unroll
        for (int u = 0; u < kKeysAhead; u++) {
            const int64_t p = w.first + w.j0 + j + u * kWaves;
            if (j + u * kWaves < w.cnt)
                kk[u] = load_f16x4(a.K + (a.ring ? p % a.ring : p) * w.row + (int64_t)w.kvh * a.hd + 4 * lane);
        }
#pragma unroll
        for (int u = 0; u < kKeysAhead; u++) {
            const int jj = j + u * kWaves;
            if (jj >= w.cnt) break;
            const int64_t dist = w.pos - (w.first + w.j0 + jj);
            float s = (w.q4.x * kk[u].x + w.q4.y * kk[u].y + w.q4.z * kk[u].z + w.q4.w * kk[u].w) * w.scale;
            if (lane < a.rel && dist < a.extent) s += a.rel_bias[dist * a.rel + lane] * rs[lane];
            for (int off = kWave / 2; off > 0; off /= 2) s += __shfl_xor(s, off, kWave);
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
        r.acc += lg[j] * (float)a.V[(a.ring ? p % a.ring : p) * w.row + (int64_t)w.kvh * a.hd + i];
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
constexpr int kWaveBatchToks = 4;

template <int NT>
struct GqaWaveSmem {
    static constexpr int NR = NT * kGqaGroup;
    float4 q[NR][kWave];
    float rs[NR][kMaxRel];
    float sink[NR];
    float wm[kGqaWaves][NR];
    float wl[kGqaWaves][NR];
    float4 wacc[kGqaWaves][kWave];
};

template <int NT>
struct GqaWaveJob {
    int kvh;
    int64_t pos0, first_min, row;
    float scale;
};

struct WaveKvStep {
    float4 kk, vv;
    float scale, rb;
    int rel;
};

__device__ __forceinline__ void gqa_wave_head(const WaveKvStep& kv, const float4& q4, const float* rs_row, float sink,
                                              float (&st)[2], float4& acc) {
    const int lane = threadIdx.x % kWave;
    float s = (q4.x * kv.kk.x + q4.y * kv.kk.y + q4.z * kv.kk.z + q4.w * kv.kk.w) * kv.scale;
    if (lane < kv.rel) s += kv.rb * rs_row[lane];
    for (int off = kWave / 2; off > 0; off /= 2) s += __shfl_xor(s, off, kWave);
    s -= sink;
    const float nm = fmaxf(st[0], s);
    const float c = st[0] == -INFINITY ? 0.0f : __expf(st[0] - nm);
    const float pw = __expf(s - nm);
    st[1] = st[1] * c + pw;
    acc.x = acc.x * c + pw * kv.vv.x, acc.y = acc.y * c + pw * kv.vv.y;
    acc.z = acc.z * c + pw * kv.vv.z, acc.w = acc.w * c + pw * kv.vv.w;
    st[0] = nm;
}

// One key step inside a wave: coalesced half4 loads for K and V, per-wave online softmax with zero barriers.
template <int NT>
__device__ __forceinline__ void gqa_wave_step(const AttendRel& a, const GqaWaveJob<NT>& w, const GqaWaveSmem<NT>& sh,
                                              int64_t p, float (&ml)[NT * kGqaGroup][2],
                                              float4 (&acc)[NT * kGqaGroup]) {
    const int lane = threadIdx.x % kWave;
    const int64_t off_kv = (a.ring ? p % a.ring : p) * w.row + (int64_t)w.kvh * kHeadDim + 4 * lane;
    WaveKvStep kv{load_f16x4(a.K + off_kv), load_f16x4(a.V + off_kv), w.scale, 0.0f, a.rel};
#pragma unroll
    for (int tk = 0; tk < NT; tk++) {
        const int64_t pt = w.pos0 + tk;
        const int64_t ft = a.window ? max(pt - a.window + 1, (int64_t)0) : 0;
        if (p < ft || p > pt) continue;
        const int64_t dist = pt - p;
        kv.rb = (lane < a.rel && dist < a.extent) ? a.rel_bias[dist * a.rel + lane] : 0.0f;
#pragma unroll
        for (int g = 0; g < kGqaGroup; g++) {
            const int r = tk * kGqaGroup + g;
            gqa_wave_head(kv, sh.q[r][lane], sh.rs[r], sh.sink[r], ml[r], acc[r]);
        }
    }
}

struct WaveSplitIds {
    int kvh, sp, splits, tok0;
};

template <int NT>
__device__ __forceinline__ void gqa_wave_merge_row(const AttendRel& a, WaveSplitIds id, int r,
                                                   const GqaWaveSmem<NT>& sh) {
    const int lane = threadIdx.x % kWave, stride = kHeadDim + 2;
    float mx = -INFINITY;
#pragma unroll
    for (int wv = 0; wv < kGqaWaves; wv++) mx = fmaxf(mx, sh.wm[wv][r]);
    const int tk = r / kGqaGroup, g = r % kGqaGroup;
    float* dst = a.scratch + (((int64_t)(id.tok0 + tk) * a.nh + id.kvh * kGqaGroup + g) * id.splits + id.sp) * stride;
    if (mx == -INFINITY) {
        if (lane == 0) dst[0] = -INFINITY, dst[1] = 0.0f;
        return;
    }
    float tl = 0.0f;
    float4 ta = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int wv = 0; wv < kGqaWaves; wv++) {
        const float wm = sh.wm[wv][r];
        if (wm == -INFINITY) continue;
        const float c = __expf(wm - mx);
        const float4 wa = sh.wacc[wv][lane];
        tl += sh.wl[wv][r] * c;
        ta.x += wa.x * c, ta.y += wa.y * c, ta.z += wa.z * c, ta.w += wa.w * c;
    }
    if (lane == 0) dst[0] = mx, dst[1] = tl;
    float* d4 = dst + 2 + 4 * lane;
    d4[0] = ta.x, d4[1] = ta.y, d4[2] = ta.z, d4[3] = ta.w;
}

// Merge the 8 wave accumulators of one split into a.scratch (runs once per split after the key loop).
template <int NT>
__device__ void gqa_wave_merge(const AttendRel& a, WaveSplitIds id, GqaWaveSmem<NT>& sh,
                               const float (&ml)[NT * kGqaGroup][2], const float4 (&acc)[NT * kGqaGroup]) {
    constexpr int NR = NT * kGqaGroup;
    const int wave = threadIdx.x / kWave, lane = threadIdx.x % kWave;
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < NR; r++) sh.wm[wave][r] = ml[r][0], sh.wl[wave][r] = ml[r][1];
    }
#pragma unroll
    for (int r = 0; r < NR; r++) {
        sh.wacc[wave][lane] = acc[r];
        __syncthreads();
        if (wave == 0) gqa_wave_merge_row<NT>(a, id, r, sh);
        __syncthreads();
    }
}

// Per-wave split-K GQA attention: coalesced half4 K/V loads, zero barriers in the key loop, shared across NT * 3 heads.
template <int NT>
__global__ void __launch_bounds__(kGqaThreads) k_attend_gqa_wave(AttendRel a, int splits, int tok0) {
    constexpr int NR = NT * kGqaGroup;
    __shared__ GqaWaveSmem<NT> sh;
    const int kvh = blockIdx.x, sp = blockIdx.y, t = threadIdx.x, wave = t / kWave, lane = t % kWave;
    const int64_t pos0 = (a.pos_dev ? *a.pos_dev : a.pos0) + tok0;
    const int64_t first_min = a.window ? max(pos0 - a.window + 1, (int64_t)0) : 0;
    const int64_t n = (pos0 + NT - 1) - first_min + 1;
    const int64_t per = (n + splits - 1) / splits;
    const int64_t jb = (int64_t)sp * per, je = min(n, jb + per);
    if (jb >= je) {
        if (t < NR) {
            const int tk = t / kGqaGroup, g = t % kGqaGroup;
            float* dst =
                a.scratch + (((int64_t)(tok0 + tk) * a.nh + kvh * kGqaGroup + g) * splits + sp) * (kHeadDim + 2);
            dst[0] = -INFINITY, dst[1] = 0.0f;
        }
        return;
    }
    GqaWaveJob<NT> w{kvh, pos0, first_min, (int64_t)a.nkv * kHeadDim, 1.0f / sqrtf((float)kHeadDim)};
    for (int idx = t; idx < NR * kWave; idx += kGqaThreads) {
        const int r = idx / kWave, l4 = idx % kWave, tk = r / kGqaGroup, g = r % kGqaGroup;
        const int64_t th = (int64_t)(tok0 + tk) * a.nh + kvh * kGqaGroup + g;
        sh.q[r][l4] = reinterpret_cast<const float4*>(a.q + th * kHeadDim)[l4];
    }
    for (int r = wave; r < NR; r += kGqaWaves) {
        const int tk = r / kGqaGroup, g = r % kGqaGroup;
        const int64_t th = (int64_t)(tok0 + tk) * a.nh + kvh * kGqaGroup + g;
        if (lane == 0) sh.sink[r] = a.sink[th];
        if (lane < a.rel) sh.rs[r][lane] = a.r[th * a.rel + lane];
    }
    __syncthreads();
    float ml[NR][2];
    float4 acc[NR];
#pragma unroll
    for (int r = 0; r < NR; r++) ml[r][0] = -INFINITY, ml[r][1] = 0.0f, acc[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int64_t j = jb + wave; j < je; j += kGqaWaves) gqa_wave_step<NT>(a, w, sh, first_min + j, ml, acc);
    gqa_wave_merge<NT>(a, {kvh, sp, splits, tok0}, sh, ml, acc);
}

void launch_gqa_wave(const AttendRel& a, int splits, int tok0, int nt, hipStream_t s) {
    const dim3 g(a.nkv, splits), b(kGqaThreads);
    if (nt == 4)
        hipLaunchKernelGGL((k_attend_gqa_wave<4>), g, b, 0, s, a, splits, tok0);
    else if (nt == 3)
        hipLaunchKernelGGL((k_attend_gqa_wave<3>), g, b, 0, s, a, splits, tok0);
    else if (nt == 2)
        hipLaunchKernelGGL((k_attend_gqa_wave<2>), g, b, 0, s, a, splits, tok0);
    else
        hipLaunchKernelGGL((k_attend_gqa_wave<1>), g, b, 0, s, a, splits, tok0);
}

__global__ void __launch_bounds__(kHeadDim) k_attend_gqa_reduce(AttendRel a, int splits) {
    const int h = blockIdx.x, tok = blockIdx.y, i = threadIdx.x, stride = kHeadDim + 2;
    const float* base = a.scratch + ((int64_t)tok * a.nh + h) * splits * stride;
    float mx = 0.0f;  // sink has logit 0, value 0
    for (int sp = 0; sp < splits; sp++) mx = fmaxf(mx, base[(int64_t)sp * stride]);
    float l = __expf(-mx), acc = 0.0f;
    for (int sp = 0; sp < splits; sp++) {
        const float* src = base + (int64_t)sp * stride;
        const float sm = src[0], sl = src[1];
        if (sl <= 0.0f) continue;
        const float c = __expf(sm - mx);
        l += sl * c;
        acc += src[2 + i] * c;
    }
    const int64_t idx = ((int64_t)tok * a.nh + h) * kHeadDim + i;
    float v = acc / l;
    if (a.gate) v *= sigmoid_f(a.gate[idx]);
    a.out[idx] = v;
    if (a.q8_q) quantize_q8_warp(v, idx, (int64_t)a.tokens * a.nh * kHeadDim, a.q8_q, a.q8_m);
}

}  // namespace

bool attend_gqa_supported(const AttendRel& a) {
    static const int mode = (int)tona::env::integer("TONA_INKLING_ATTN", 3);
    if (mode >= 2 && attend_tile_supported(a)) return false;
    return mode >= 3 && a.tokens <= 8 && a.scratch && a.nh == kGqaGroup * a.nkv && a.hd == kHeadDim && a.rel <= kMaxRel;
}

void attend_rel(const AttendRel& a, hipStream_t s) {
    static const int mode =
        (int)tona::env::integer("TONA_INKLING_ATTN", 3);  // 0: basic, 1: wave, 2: tiled, 3: + decode GQA split-K
    if (mode >= 2 && attend_tile_supported(a)) return attend_tile(a, s);
    if (attend_gqa_supported(a)) {
        for (int tok0 = 0; tok0 < a.tokens; tok0 += kWaveBatchToks)
            launch_gqa_wave(a, kAttnSplits, tok0, std::min(kWaveBatchToks, a.tokens - tok0), s);
        hipLaunchKernelGGL(k_attend_gqa_reduce, dim3(a.nh, a.tokens), dim3(kHeadDim), 0, s, a, kAttnSplits);
        return;
    }
    const bool wave_kernel = mode != 0;
    if (wave_kernel && a.hd == kHeadDim && a.rel <= kMaxRel) {
        hipLaunchKernelGGL(k_attend_wave, dim3(a.nh, a.tokens), dim3(kWaves * kWave), 0, s, a);
        return;
    }
    hipLaunchKernelGGL(k_attend_rel, dim3(a.nh, a.tokens), dim3(kThreads), 0, s, a);
}

}  // namespace tona::gpu::inkling
