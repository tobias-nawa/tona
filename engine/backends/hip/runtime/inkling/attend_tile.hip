// Query-tiled attention for the prompt chunks and verify passes of Inkling-2-Mini: one block takes 8 consecutive
// tokens and the 3 query heads of one KV head (24 rows), loads the keys and values in tiles of 32 into the LDS once and
// uses each tile for all 24 rows. The one-block-per-(head, token) kernels re-read the whole key range from the L2 for
// every query: at 4,000 tokens of context that was half of the prefill time. Same arithmetic per logit as k_attend_rel
// (the dot and the bias sum in the same order); only the running softmax is split in tiles of 32 instead of 512.
// Requires 24 query heads over 8 KV heads, head dim 128, 16 bias terms.
#include <cmath>

#include "backends/hip/runtime/inkling/kernels.h"
#include "backends/hip/runtime/inkling/reduce_dev.h"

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
            kk = load_f16x4(a.K + at);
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
            vv = load_f16x4(a.V + at);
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

}  // namespace

bool attend_tile_supported(const AttendRel& a) {
    return a.nh == kGroup * a.nkv && a.hd == kD && a.rel == kRel && a.tokens > 1;
}

void attend_tile(const AttendRel& a, hipStream_t s) {
    hipLaunchKernelGGL(k_attend_tile, dim3(a.nkv, (a.tokens + kTq - 1) / kTq), dim3(kThreads), 0, s, a);
}

}  // namespace tona::gpu::inkling
