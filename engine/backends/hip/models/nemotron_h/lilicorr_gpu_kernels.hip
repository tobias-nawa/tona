// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Standalone HIP kernels for the LiLiCorr DFlash speculative decoding scorer (gpu/lilicorr_gpu.h).
// Compiled in its own translation unit outside k_mega, so target megakernel VGPRs are completely unaffected.
#include <hip/hip_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

#include "backends/hip/kernels/matvec/matvec_dev.h"
#include "backends/hip/kernels/mega_dev.h"
#include "backends/hip/models/nemotron_h/lilicorr_linear.h"
#include "backends/hip/runtime/lilicorr_gpu.h"

namespace tona::gpu::lc {

namespace {

constexpr int kTopkTpb = 128;
constexpr int kMaxTopK = 16;
constexpr float kFeatureNormEps = 1.0e-5f;

struct TopkItem {
    float val;
    int32_t id;
};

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

__device__ __forceinline__ void write_norm_feat(float* dst, double lp, double lp0, int r, int k, const TopkArgs& a) {
    float u[5];
    u[0] = (float)lp;
    u[1] = (float)exp(lp);
    u[2] = r == 0 ? 0.0f : (float)(lp - lp0);
    u[3] = k == 1 ? 0.0f : (float)r / (float)(k - 1);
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

// Packs feat_taps[k][b][c] (stride bmax*d) into feat[b][k*d + c]
__global__ void __launch_bounds__(256) k_lc_feat_pack(FeatPackArgs a) {
    const int64_t total = (int64_t)a.nb * a.n_taps * a.d;
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= total) return;
    const int c = (int)(i % a.d);
    const int64_t bk = i / a.d;
    const int k = (int)(bk % a.n_taps), b = (int)(bk / a.n_taps);
    a.feat[i] = a.taps[((int64_t)k * a.bmax + b) * a.d + c];
}

__device__ __forceinline__ uint32_t topk_visit(float raw, int32_t id, int K, TopkItem* loc, float& cut_val,
                                               int32_t& cut_id) {
    const uint32_t nan = raw != raw ? 1u : 0u;
    const float val = logit_clamp(raw);
    if (val > cut_val || (val == cut_val && id < cut_id)) {
        topk_insert(loc, K, {val, id});
        cut_val = loc[K - 1].val;
        cut_id = loc[K - 1].id;
    }
    return nan;
}

// Scans contiguous vocab chunk [v0, v1) per thread with float4 coalesced loads and scalar cutoff skip; returns NaN
// count.
__device__ __forceinline__ uint32_t topk_scan_chunk(const float* lg, int64_t v0, int64_t v1, int K, TopkItem* loc) {
    for (int i = 0; i < K; i++) loc[i] = {-__FLT_MAX__, INT32_MAX};
    if (v0 >= v1) return 0;
    float cut_val = -__FLT_MAX__;
    int32_t cut_id = INT32_MAX;
    uint32_t nans = 0;
    const int64_t v0_a = (v0 + 3) & ~3LL;
    const int64_t v1_a = v1 & ~3LL;
    const int64_t mid_beg = min(v0_a, v1);
    const int64_t mid_end = max(mid_beg, v1_a);
    for (int64_t v = v0 + threadIdx.x; v < mid_beg; v += kTopkTpb)
        nans += topk_visit(lg[v], (int32_t)v, K, loc, cut_val, cut_id);
    for (int64_t v = mid_beg + (int64_t)threadIdx.x * 4; v < mid_end; v += (int64_t)kTopkTpb * 4) {
        const float4 r = *reinterpret_cast<const float4*>(lg + v);
        nans += topk_visit(r.x, (int32_t)v, K, loc, cut_val, cut_id);
        nans += topk_visit(r.y, (int32_t)(v + 1), K, loc, cut_val, cut_id);
        nans += topk_visit(r.z, (int32_t)(v + 2), K, loc, cut_val, cut_id);
        nans += topk_visit(r.w, (int32_t)(v + 3), K, loc, cut_val, cut_id);
    }
    for (int64_t v = mid_end + threadIdx.x; v < v1; v += kTopkTpb)
        nans += topk_visit(lg[v], (int32_t)v, K, loc, cut_val, cut_id);
    return nans;
}

// Fast FP32 __expf sum over [v0, v1) with float4 coalesced loads (FP64 exp() runs at 1/32 rate on RDNA4).
__device__ __forceinline__ double topk_sum_exp(const float* lg, int64_t v0, int64_t v1, float mx) {
    if (v0 >= v1) return 0.0;
    float z = 0.0f;
    const int64_t v0_a = (v0 + 3) & ~3LL;
    const int64_t v1_a = v1 & ~3LL;
    const int64_t mid_beg = min(v0_a, v1);
    const int64_t mid_end = max(mid_beg, v1_a);
    for (int64_t v = v0 + threadIdx.x; v < mid_beg; v += kTopkTpb) z += __expf(logit_clamp(lg[v]) - mx);
    for (int64_t v = mid_beg + (int64_t)threadIdx.x * 4; v < mid_end; v += (int64_t)kTopkTpb * 4) {
        const float4 r = *reinterpret_cast<const float4*>(lg + v);
        z += __expf(logit_clamp(r.x) - mx) + __expf(logit_clamp(r.y) - mx) + __expf(logit_clamp(r.z) - mx) +
             __expf(logit_clamp(r.w) - mx);
    }
    for (int64_t v = mid_end + threadIdx.x; v < v1; v += kTopkTpb) z += __expf(logit_clamp(lg[v]) - mx);
    return (double)z;
}

// Stage 1: kTopkSplits blocks per slot scan contiguous vocab slices in parallel with scalar cutoff filtering
// spill-limit: tona::gpu::lc::k_lc_topk_part vgpr=0 sgpr=0 scratch=272: local array indexed at run time lives in
// scratch, no register spilled
__global__ void __launch_bounds__(kTopkTpb) k_lc_topk_part(TopkArgs a) {
    __shared__ TopkItem sh_top[kTopkTpb][kMaxTopK];
    __shared__ double sh_z[kTopkTpb];
    const int s = blockIdx.x, p = blockIdx.y, tid = threadIdx.x, K = a.top_k;
    const int64_t chunk = (a.vocab + kTopkSplits - 1) / kTopkSplits;
    const int64_t v0 = (int64_t)p * chunk, v1 = min(a.vocab, v0 + chunk);
    const float* lg = a.logits + (int64_t)s * a.vocab;

    TopkItem loc[kMaxTopK];
    const uint32_t nans = topk_scan_chunk(lg, v0, v1, K, loc);
    if (nans) atomicAdd(a.nan_cnt, nans);
    for (int i = 0; i < K; i++) sh_top[tid][i] = loc[i];
    __syncthreads();
    for (int step = kTopkTpb / 2; step > 0; step /= 2) {
        if (tid < step) topk_merge(sh_top[tid], sh_top[tid + step], K);
        __syncthreads();
    }

    const int slot_p = s * kTopkSplits + p;
    const float mx_f = v0 < v1 ? sh_top[0][0].val : -INFINITY;
    sh_z[tid] = v0 < v1 ? topk_sum_exp(lg, v0, v1, mx_f) : 0.0;
    __syncthreads();
    for (int step = kTopkTpb / 2; step > 0; step /= 2) {
        if (tid < step) sh_z[tid] += sh_z[tid + step];
        __syncthreads();
    }
    if (tid < K) {
        a.part_val[(int64_t)slot_p * K + tid] = sh_top[0][tid].val;
        a.part_id[(int64_t)slot_p * K + tid] = sh_top[0][tid].id;
    }
    if (tid == 0) a.part_mx[slot_p] = (double)mx_f, a.part_z[slot_p] = sh_z[0];
}

// Stage 2: 1 wave per slot merges the kTopkSplits partial top-K lists and double-precision logsumexp
// spill-limit: tona::gpu::lc::k_lc_topk_finish vgpr=0 sgpr=0 scratch=144: local array indexed at run time lives in
// scratch, no register spilled
__global__ void __launch_bounds__(WAVE) k_lc_topk_finish(TopkArgs a) {
    __shared__ TopkItem sh_top[kTopkSplits][kMaxTopK];
    __shared__ double sh_z[kTopkSplits];
    const int s = blockIdx.x, tid = threadIdx.x, K = a.top_k;
    if (tid < kTopkSplits) {
        const int slot_p = s * kTopkSplits + tid;
        for (int i = 0; i < K; i++)
            sh_top[tid][i] = {a.part_val[(int64_t)slot_p * K + i], a.part_id[(int64_t)slot_p * K + i]};
    }
    wave_lds_barrier();
    for (int step = kTopkSplits / 2; step > 0; step /= 2) {
        if (tid < step) topk_merge(sh_top[tid], sh_top[tid + step], K);
        wave_lds_barrier();
    }
    const double mx = (double)sh_top[0][0].val;
    if (tid < kTopkSplits) {
        const int slot_p = s * kTopkSplits + tid;
        const double zp = a.part_z[slot_p];
        sh_z[tid] = zp > 0.0 ? zp * exp(a.part_mx[slot_p] - mx) : 0.0;
    }
    wave_lds_barrier();
    if (tid == 0) {
        double tot = 0.0;
        for (int i = 0; i < kTopkSplits; i++) tot += sh_z[i];
        sh_z[0] = tot;
    }
    wave_lds_barrier();
    if (tid < K) {
        const double log_z = log(sh_z[0]);
        const double lp = ((double)sh_top[0][tid].val - mx) - log_z;
        const int64_t node = (int64_t)s * K + tid;
        a.cands[node] = sh_top[0][tid].id;
        write_norm_feat(a.feats + node * 5, lp, -log_z, tid, K, a);
    }
}

// 4-stream node sum: x[s, r] += pass_states[s] + feat_out[s, r] + slot_emb[s] + rank_emb[r]
__global__ void __launch_bounds__(256) k_lc_combine(CombineArgs a) {
    const int64_t total = (int64_t)a.slots * a.top_k * a.hidden;
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= total) return;
    const int c = (int)(i % a.hidden), node = (int)(i / a.hidden);
    const int s = node / a.top_k, r = node % a.top_k;
    a.x[i] += a.pass_states[(int64_t)s * a.hidden + c] + a.feat_out[i] + a.slot_emb[(int64_t)s * a.hidden + c] +
              a.rank_emb[(int64_t)r * a.hidden + c];
}

// RMSNorm per row: y[r] = x[r] * rsqrt(mean(x[r]^2) + eps) * w
__global__ void __launch_bounds__(256) k_lc_rmsnorm(RmsNormArgs a) {
    __shared__ float red[8];
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid % WAVE, wv = tid / WAVE;
    const float* xr = a.x + (int64_t)row * a.cols;
    float* yr = a.y + (int64_t)row * a.cols;
    float ss = 0.0f;
    for (int i = tid; i < a.cols; i += 256) ss += xr[i] * xr[i];
    ss = wave_sum(ss);
    if (lane == 0) red[wv] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int i = 0; i < 8; i++) tot += red[i];
    const float sc = rsqrtf(tot / (float)a.cols + a.eps);
    for (int i = tid; i < a.cols; i += 256) yr[i] = xr[i] * sc * a.w[i];
}

// Bidirectional multi-head attention over N nodes (4 waves per block, 1 wave per (head, query_node); dynamic LDS holds
// 4 * N scores). attention_bias layout in GGUF is [key_node, query_node, head].
__global__ void __launch_bounds__(128) k_lc_attn(AttnArgs a) {
    extern __shared__ float sh_sc[];
    const int wv = threadIdx.x / WAVE, lane = threadIdx.x % WAVE;
    const int idx = blockIdx.x * 4 + wv;
    if (idx >= a.heads * a.nodes) return;
    const int h = idx / a.nodes, qi = idx % a.nodes;
    const int hd = a.hidden / a.heads;
    const float scale = rsqrtf((float)hd);
    const float* q = a.qkv + (int64_t)qi * 3 * a.hidden + (int64_t)h * hd;
    const float* bh = a.bias + ((int64_t)h * a.nodes + qi) * a.nodes;
    float* sc = sh_sc + wv * a.nodes;

    float mx = -INFINITY;
    for (int ki = 0; ki < a.nodes; ki++) {
        const float* k = a.qkv + (int64_t)ki * 3 * a.hidden + a.hidden + (int64_t)h * hd;
        float dot = 0.0f;
        for (int d = lane; d < hd; d += WAVE) dot += q[d] * k[d];
        const float s = wave_sum(dot) * scale + bh[ki];
        if (lane == 0) sc[ki] = s;
        mx = fmaxf(mx, s);
    }
    wave_lds_barrier();
    float sum = 0.0f;
    for (int ki = lane; ki < a.nodes; ki += WAVE) {
        const float e = __expf(sc[ki] - mx);
        sc[ki] = e;
        sum += e;
    }
    const float inv = 1.0f / wave_sum(sum);
    wave_lds_barrier();
    float* dst = a.ctx + (int64_t)qi * a.hidden + (int64_t)h * hd;
    for (int d = lane; d < hd; d += WAVE) {
        float acc = 0.0f;
        for (int ki = 0; ki < a.nodes; ki++) {
            const float* v = a.qkv + (int64_t)ki * 3 * a.hidden + 2 * a.hidden + (int64_t)h * hd;
            acc += sc[ki] * v[d];
        }
        dst[d] = acc * inv;
    }
}

// Builds [x_hat_n || a_hat || (x_hat_n * a_hat)] for each node n
__global__ void __launch_bounds__(256) k_lc_factor_in(FactorInArgs a) {
    const int64_t total = (int64_t)a.nodes * a.hidden;
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= total) return;
    const int64_t n = i / a.hidden, c = i % a.hidden;
    const float xv = a.x_hat[i], av = a.a_hat[c];
    float* dst = a.out + n * 3 * a.hidden;
    dst[c] = xv;
    dst[a.hidden + c] = av;
    dst[2 * a.hidden + c] = xv * av;
}

// L2 norm in place: x[r] /= max(||x[r]||_2, eps)
__global__ void __launch_bounds__(256) k_lc_l2norm(L2NormArgs a) {
    __shared__ float red[8];
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid % WAVE, wv = tid / WAVE;
    float* xr = a.x + (int64_t)row * a.cols;
    float ss = 0.0f;
    for (int i = tid; i < a.cols; i += 256) ss += xr[i] * xr[i];
    ss = wave_sum(ss);
    if (lane == 0) red[wv] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int i = 0; i < 8; i++) tot += red[i];
    const float inv = 1.0f / fmaxf(sqrtf(tot), a.eps);
    for (int i = tid; i < a.cols; i += 256) xr[i] *= inv;
}

// Scaled cosine scores: 4 waves per block, 1 wave per score entry (first K entries -> first_scores, rest ->
// trans_scores)
__global__ void __launch_bounds__(128) k_lc_cosine(CosineArgs a) {
    const int wv = threadIdx.x / WAVE, lane = threadIdx.x % WAVE;
    const int idx = blockIdx.x * 4 + wv;
    const int K = a.top_k, total = K + (a.slots - 1) * K * K;
    if (idx >= total) return;
    const float *va = nullptr, *vb = nullptr;
    if (idx < K) {
        va = a.anchor_v;
        vb = a.in_v + (int64_t)idx * a.factor_dim;
    } else {
        const int t = idx - K, s = 1 + t / (K * K), i = (t / K) % K, j = t % K;
        va = a.out_v + (int64_t)((s - 1) * K + i) * a.factor_dim;
        vb = a.in_v + (int64_t)(s * K + j) * a.factor_dim;
    }
    float dot = 0.0f;
    for (int d = lane; d < a.factor_dim; d += WAVE) dot += va[d] * vb[d];
    const float sc = wave_sum(dot) * a.logit_scale;
    if (lane == 0) {
        if (idx < K)
            a.first_scores[idx] = sc;
        else
            a.trans_scores[idx - K] = sc;
    }
}

}  // namespace

void launch_feat_pack(const FeatPackArgs& a, hipStream_t st) {
    const int64_t total = (int64_t)a.nb * a.n_taps * a.d;
    k_lc_feat_pack<<<(unsigned)((total + 255) / 256), 256, 0, st>>>(a);
}

void launch_topk_feat(const TopkArgs& a, hipStream_t st) {
    k_lc_topk_part<<<dim3((unsigned)a.slots, kTopkSplits), kTopkTpb, 0, st>>>(a);
    k_lc_topk_finish<<<(unsigned)a.slots, WAVE, 0, st>>>(a);
}

void launch_linear(const LinearArgs& a, hipStream_t st) {
    const dim3 grid((unsigned)((a.L.out + kLcBn - 1) / kLcBn), (unsigned)((a.nb + kLcBm - 1) / kLcBm));
    k_lc_linear<<<grid, 128, 0, st>>>(a);
}

void launch_combine(const CombineArgs& a, hipStream_t st) {
    const int64_t total = (int64_t)a.slots * a.top_k * a.hidden;
    k_lc_combine<<<(unsigned)((total + 255) / 256), 256, 0, st>>>(a);
}

void launch_rmsnorm(const RmsNormArgs& a, hipStream_t st) { k_lc_rmsnorm<<<a.rows, 256, 0, st>>>(a); }

void launch_attn(const AttnArgs& a, hipStream_t st) {
    const int total = a.heads * a.nodes;
    const size_t lds = (size_t)4 * a.nodes * sizeof(float);
    k_lc_attn<<<(unsigned)((total + 3) / 4), 128, lds, st>>>(a);
}

void launch_factor_in(const FactorInArgs& a, hipStream_t st) {
    const int64_t total = (int64_t)a.nodes * a.hidden;
    k_lc_factor_in<<<(unsigned)((total + 255) / 256), 256, 0, st>>>(a);
}

void launch_l2norm(const L2NormArgs& a, hipStream_t st) { k_lc_l2norm<<<a.rows, 256, 0, st>>>(a); }

void launch_cosine(const CosineArgs& a, hipStream_t st) {
    const int total = a.top_k + (a.slots - 1) * a.top_k * a.top_k;
    k_lc_cosine<<<(unsigned)((total + 3) / 4), 128, 0, st>>>(a);
}

}  // namespace tona::gpu::lc
