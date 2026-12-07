// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// LiLiCorr candidate selection on the GPU: top-K of every mask slot's logits plus the log-softmax features of the K
// candidates (5 values, LayerNorm'ed), in two kernels (partial scan, merge). Ties go to the smaller token id like
// ref::LiLiCorr (cpu/lilicorr.cpp); NaN counts as the smallest value and +-inf as the finite extremes
// (backend/nan_guard.h).
#pragma once
#include <cuda_runtime.h>

#include <cfloat>
#include <cstdint>

namespace tona::cuda::kern::lc {

constexpr int kTopkSplits = 8;
constexpr int kTopkTpb = 128;
constexpr int kMaxTopK = 16;
constexpr float kFeatureNormEps = 1.0e-5f;

struct TopkItem {
    float val;
    int32_t id;
};

struct TopkArgs {
    const float *logits, *norm_w, *norm_b;
    int32_t* cands;
    float* feats;
    uint32_t* nan_cnt;
    float* part_val;
    int32_t* part_id;
    double *part_mx, *part_z;
    int64_t vocab;
    int slots, top_k;
};

__device__ __forceinline__ float clamp_logit(float v) { return v != v ? -FLT_MAX : fminf(fmaxf(v, -FLT_MAX), FLT_MAX); }

__device__ __forceinline__ bool topk_better(TopkItem a, TopkItem b) {
    return a.val > b.val || (a.val == b.val && a.id < b.id);
}

__device__ __forceinline__ void topk_insert(TopkItem* arr, int k, TopkItem x) {
    if (!topk_better(x, arr[k - 1])) return;
    int pos = k - 1;
    while (pos > 0 && topk_better(x, arr[pos - 1])) {
        arr[pos] = arr[pos - 1];
        pos--;
    }
    arr[pos] = x;
}

__device__ __forceinline__ void topk_merge(TopkItem* dst, const TopkItem* b, int k) {
    TopkItem tmp[kMaxTopK];
    int ia = 0, ib = 0;
    for (int i = 0; i < k; i++) tmp[i] = topk_better(dst[ia], b[ib]) ? dst[ia++] : b[ib++];
    for (int i = 0; i < k; i++) dst[i] = tmp[i];
}

// 5 features of candidate rank r (log-prob, prob, gap to the best, rank fraction, is-best), then LayerNorm
__device__ __forceinline__ void write_norm_feat(float* dst, double lp, double lp0, int r, const TopkArgs& a) {
    float u[5];
    u[0] = (float)lp;
    u[1] = (float)exp(lp);
    u[2] = r == 0 ? 0.0f : (float)(lp - lp0);
    u[3] = a.top_k == 1 ? 0.0f : (float)r / (float)(a.top_k - 1);
    u[4] = r == 0 ? 1.0f : 0.0f;
    double sum = 0.0;
    for (int i = 0; i < 5; i++) sum += (double)u[i];
    const double mean = sum / 5.0;
    double var = 0.0;
    for (int i = 0; i < 5; i++) {
        const double d = (double)u[i] - mean;
        u[i] = (float)d;
        var += d * d;
    }
    const float inv = 1.0f / sqrtf((float)(var / 5.0) + kFeatureNormEps);
    for (int i = 0; i < 5; i++) dst[i] = u[i] * inv * a.norm_w[i] + a.norm_b[i];
}

// One thread's strided scan of [v0, v1); returns its NaN count
__device__ __forceinline__ uint32_t topk_scan(const float* lg, int64_t v0, int64_t v1, int K, TopkItem* loc) {
    for (int i = 0; i < K; i++) loc[i] = {-FLT_MAX, INT32_MAX};
    float cut_val = -FLT_MAX;
    int32_t cut_id = INT32_MAX;
    uint32_t nans = 0;
    for (int64_t v = v0 + threadIdx.x; v < v1; v += kTopkTpb) {
        const float raw = lg[v];
        nans += raw != raw;
        const float val = clamp_logit(raw);
        if (val > cut_val || (val == cut_val && (int32_t)v < cut_id)) {
            topk_insert(loc, K, {val, (int32_t)v});
            cut_val = loc[K - 1].val;
            cut_id = loc[K - 1].id;
        }
    }
    return nans;
}

// Stage 1: kTopkSplits blocks per slot scan contiguous vocabulary slices
static __global__ void __launch_bounds__(kTopkTpb) k_lc_topk_part(TopkArgs a) {
    __shared__ TopkItem sh_top[kTopkTpb][kMaxTopK];
    __shared__ float sh_z[kTopkTpb];
    const int s = blockIdx.x, p = blockIdx.y, tid = threadIdx.x, K = a.top_k;
    const int64_t chunk = (a.vocab + kTopkSplits - 1) / kTopkSplits;
    const int64_t v0 = (int64_t)p * chunk, v1 = min(a.vocab, v0 + chunk);
    const float* lg = a.logits + (int64_t)s * a.vocab;
    TopkItem loc[kMaxTopK];
    const uint32_t nans = topk_scan(lg, v0, v1, K, loc);
    if (nans) atomicAdd(a.nan_cnt, nans);
    for (int i = 0; i < K; i++) sh_top[tid][i] = loc[i];
    __syncthreads();
    for (int step = kTopkTpb / 2; step > 0; step /= 2) {
        if (tid < step) topk_merge(sh_top[tid], sh_top[tid + step], K);
        __syncthreads();
    }
    const int slot_p = s * kTopkSplits + p;
    const float mx = v0 < v1 ? sh_top[0][0].val : -FLT_MAX;
    float z_part = 0.0f;
    for (int64_t v = v0 + tid; v < v1; v += kTopkTpb) z_part += expf(clamp_logit(lg[v]) - mx);
    sh_z[tid] = z_part;
    __syncthreads();
    for (int step = kTopkTpb / 2; step > 0; step /= 2) {
        if (tid < step) sh_z[tid] += sh_z[tid + step];
        __syncthreads();
    }
    if (tid < K) {
        a.part_val[(int64_t)slot_p * K + tid] = sh_top[0][tid].val;
        a.part_id[(int64_t)slot_p * K + tid] = sh_top[0][tid].id;
    }
    if (tid == 0) a.part_mx[slot_p] = (double)mx, a.part_z[slot_p] = (double)sh_z[0];
}

// Stage 2: one warp per slot merges the partial lists and finishes the log-sum-exp in double
static __global__ void __launch_bounds__(32) k_lc_topk_finish(TopkArgs a) {
    __shared__ TopkItem sh_top[kTopkSplits][kMaxTopK];
    __shared__ double sh_z[kTopkSplits];
    const int s = blockIdx.x, tid = threadIdx.x, K = a.top_k;
    if (tid < kTopkSplits) {
        const int slot_p = s * kTopkSplits + tid;
        for (int i = 0; i < K; i++)
            sh_top[tid][i] = {a.part_val[(int64_t)slot_p * K + i], a.part_id[(int64_t)slot_p * K + i]};
    }
    __syncwarp();
    for (int step = kTopkSplits / 2; step > 0; step /= 2) {
        if (tid < step) topk_merge(sh_top[tid], sh_top[tid + step], K);
        __syncwarp();
    }
    const double mx = (double)sh_top[0][0].val;
    if (tid < kTopkSplits) {
        const int slot_p = s * kTopkSplits + tid;
        const double zp = a.part_z[slot_p];
        sh_z[tid] = zp > 0.0 ? zp * exp(a.part_mx[slot_p] - mx) : 0.0;
    }
    __syncwarp();
    if (tid == 0) {
        double tot = 0.0;
        for (int i = 0; i < kTopkSplits; i++) tot += sh_z[i];
        sh_z[0] = tot;
    }
    __syncwarp();
    if (tid < K) {
        const double log_z = log(sh_z[0]);
        const double lp = ((double)sh_top[0][tid].val - mx) - log_z;
        const int64_t node = (int64_t)s * K + tid;
        a.cands[node] = sh_top[0][tid].id;
        write_norm_feat(a.feats + node * 5, lp, -log_z, tid, a);
    }
}

inline void launch_topk_feat(const TopkArgs& a, cudaStream_t st) {
    k_lc_topk_part<<<dim3((unsigned)a.slots, kTopkSplits), kTopkTpb, 0, st>>>(a);
    k_lc_topk_finish<<<(unsigned)a.slots, 32, 0, st>>>(a);
}

}  // namespace tona::cuda::kern::lc
