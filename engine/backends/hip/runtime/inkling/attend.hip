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
            const float* k = a.K + (a.ring ? p % a.ring : p) * a.nkv * a.hd + (int64_t)kvh * a.hd;
            float dot = 0;
            for (int e = 0; e < a.hd; e++) dot += q[e] * k[e];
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
            acc += lg[j] * a.V[(a.ring ? p % a.ring : p) * a.nkv * a.hd + (int64_t)kvh * a.hd + i];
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
                kk[u] = reinterpret_cast<const float4*>(a.K + (a.ring ? p % a.ring : p) * w.row +
                                                        (int64_t)w.kvh * a.hd)[lane];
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
        r.acc += lg[j] * a.V[(a.ring ? p % a.ring : p) * w.row + (int64_t)w.kvh * a.hd + i];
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

}  // namespace

void attend_rel(const AttendRel& a, hipStream_t s) {
    static const int mode =
        (int)tona::env::integer("TONA_INKLING_ATTN", 2);  // 0: one block per query head, 1: wave, 2: tiled
    if (mode >= 2 && attend_tile_supported(a)) return attend_tile(a, s);
    const bool wave_kernel = mode != 0;
    if (wave_kernel && a.hd == kHeadDim && a.rel <= kMaxRel) {
        hipLaunchKernelGGL(k_attend_wave, dim3(a.nh, a.tokens), dim3(kWaves * kWave), 0, s, a);
        return;
    }
    hipLaunchKernelGGL(k_attend_rel, dim3(a.nh, a.tokens), dim3(kThreads), 0, s, a);
}

}  // namespace tona::gpu::inkling
