#include <cmath>

#include "gpu/inkling/kernels.h"
#include "gpu/inkling/reduce_dev.h"

namespace tona::gpu::inkling {

namespace {

constexpr int kThreads = 256;
constexpr int kHeadDim = 128;  // two groups of 128 threads share the value sum
constexpr int kMaxRel = 32;

// One block per query head. Version 1: the logits of the head go to the scratch in global memory, three passes over
// the cache (logits, softmax, values); a split over the context comes with the speed work.
__global__ void k_attend_rel(AttendRel a) {
    __shared__ float rs[kMaxRel], part[kHeadDim];
    const int h = blockIdx.x, t = threadIdx.x;
    const int kvh = h / (a.nh / a.nkv);
    const int64_t n = a.pos - a.first + 1;
    float* lg = a.scratch + (int64_t)h * (n + 1);
    if (t < a.rel) rs[t] = a.r[h * a.rel + t];
    __syncthreads();
    const float scale = 1.0f / sqrtf((float)a.hd);
    float mx = 0.0f;  // the sink's logit
    for (int64_t j = t; j < n; j += kThreads) {
        const int64_t p = a.first + j;
        const float* k = a.K + (a.ring ? p % a.ring : p) * a.nkv * a.hd + (int64_t)kvh * a.hd;
        float dot = 0;
        for (int i = 0; i < a.hd; i++) dot += a.q[h * a.hd + i] * k[i];
        const int64_t dist = a.pos - p;
        float bias = 0;
        if (dist < a.extent)
            for (int i = 0; i < a.rel; i++) bias += a.rel_bias[dist * a.rel + i] * rs[i];
        lg[j] = dot * scale + (bias - a.sink[h]);
        mx = fmaxf(mx, lg[j]);
    }
    mx = block_max(mx);
    float sum = 0;
    for (int64_t j = t; j < n; j += kThreads) sum += (lg[j] = expf(lg[j] - mx));
    sum = block_sum(sum) + expf(0.0f - mx);
    const int i = t % kHeadDim, g = t / kHeadDim;
    float acc = 0;
    for (int64_t j = g; j < n; j += 2) {
        const int64_t p = a.first + j;
        acc += lg[j] * a.V[(a.ring ? p % a.ring : p) * a.nkv * a.hd + (int64_t)kvh * a.hd + i];
    }
    if (g == 1) part[i] = acc;
    __syncthreads();
    if (g == 0) a.out[h * a.hd + i] = (acc + part[i]) / sum;
}

}  // namespace

void attend_rel(const AttendRel& a, hipStream_t s) {
    hipLaunchKernelGGL(k_attend_rel, dim3(a.nh), dim3(kThreads), 0, s, a);
}

}  // namespace tona::gpu::inkling
