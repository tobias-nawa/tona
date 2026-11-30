#include <cmath>

#include "gpu/inkling/kernels.h"
#include "gpu/inkling/reduce_dev.h"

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

}  // namespace

void attend_rel(const AttendRel& a, hipStream_t s) {
    hipLaunchKernelGGL(k_attend_rel, dim3(a.nh, a.tokens), dim3(kThreads), 0, s, a);
}

}  // namespace tona::gpu::inkling
