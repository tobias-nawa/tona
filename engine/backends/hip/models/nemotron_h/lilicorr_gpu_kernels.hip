// Standalone HIP kernels for the LiLiCorr DFlash speculative decoding scorer (gpu/lilicorr_gpu.h).
// Compiled in its own translation unit outside k_mega, so target megakernel VGPRs are completely unaffected.
#include <hip/hip_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

#include "backends/hip/kernels/matvec/matvec_dev.h"
#include "backends/hip/kernels/mega_dev.h"
#include "backends/hip/runtime/lilicorr_gpu.h"
#include "base/env.h"

namespace tona::gpu::lc {

namespace {

constexpr int kTopkTpb = 128;
constexpr int kMaxTopK = 16;
constexpr float kFeatureNormEps = 1.0e-5f;

// NVFP4 E2M1 doubled codes (matches model/quant.cpp kFp4Doubled)
__device__ constexpr float kFp4Doubled[16] = {0.0f, 1.0f,  2.0f,  3.0f,  4.0f,  6.0f,  8.0f,  12.0f,
                                              0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f};

// UE4M3 scale byte halved (exact match to model/quant.cpp ue4m3_half and matvec_q8_nvfp4.h)
__device__ __forceinline__ float lc_ue4m3_half(uint32_t x) {
    const int e = (x >> 3) & 0xF, m = x & 7;
    const float sub = (float)m * 0x1p-10f;
    const float nrm = (float)(8 + m) * __uint_as_float((uint32_t)(e - 11 + 127) << 23);
    return x == 0x7F ? 0.0f : (e == 0 ? sub : nrm);
}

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

// Scans contiguous vocab chunk [v0, v1) per thread with scalar cutoff skip; returns NaN count
__device__ __forceinline__ uint32_t topk_scan_chunk(const float* lg, int64_t v0, int64_t v1, int K, TopkItem* loc) {
    for (int i = 0; i < K; i++) loc[i] = {-__FLT_MAX__, INT32_MAX};
    float cut_val = -__FLT_MAX__;
    int32_t cut_id = INT32_MAX;
    uint32_t nans = 0;
    for (int64_t v = v0 + threadIdx.x; v < v1; v += kTopkTpb) {
        const float raw = lg[v];
        if (raw != raw) nans++;
        const float val = logit_clamp(raw);
        if (val > cut_val || (val == cut_val && (int32_t)v < cut_id)) {
            topk_insert(loc, K, {val, (int32_t)v});
            cut_val = loc[K - 1].val;
            cut_id = loc[K - 1].id;
        }
    }
    return nans;
}

// Stage 1: kTopkSplits blocks per slot scan contiguous vocab slices in parallel with scalar cutoff filtering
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
    const double mx = v0 < v1 ? (double)sh_top[0][0].val : -INFINITY;
    double z_part = 0.0;
    for (int64_t v = v0 + tid; v < v1; v += kTopkTpb) z_part += exp((double)logit_clamp(lg[v]) - mx);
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
    if (tid == 0) a.part_mx[slot_p] = mx, a.part_z[slot_p] = sh_z[0];
}

// Stage 2: 1 wave per slot merges the kTopkSplits partial top-K lists and double-precision logsumexp
__global__ void __launch_bounds__(WAVE) k_lc_topk_finish(TopkArgs a) {
    __shared__ TopkItem sh_top[kTopkSplits][kMaxTopK];
    __shared__ double sh_z[kTopkSplits];
    const int s = blockIdx.x, tid = threadIdx.x, K = a.top_k;
    if (tid < kTopkSplits) {
        const int slot_p = s * kTopkSplits + tid;
        for (int i = 0; i < K; i++)
            sh_top[tid][i] = {a.part_val[(int64_t)slot_p * K + i], a.part_id[(int64_t)slot_p * K + i]};
    }
    __builtin_amdgcn_wave_barrier();
    for (int step = kTopkSplits / 2; step > 0; step /= 2) {
        if (tid < step) topk_merge(sh_top[tid], sh_top[tid + step], K);
        __builtin_amdgcn_wave_barrier();
    }
    const double mx = (double)sh_top[0][0].val;
    if (tid < kTopkSplits) {
        const int slot_p = s * kTopkSplits + tid;
        const double zp = a.part_z[slot_p];
        sh_z[tid] = zp > 0.0 ? zp * exp(a.part_mx[slot_p] - mx) : 0.0;
    }
    __builtin_amdgcn_wave_barrier();
    if (tid == 0) {
        double tot = 0.0;
        for (int i = 0; i < kTopkSplits; i++) tot += sh_z[i];
        sh_z[0] = tot;
    }
    __builtin_amdgcn_wave_barrier();
    if (tid < K) {
        const double log_z = log(sh_z[0]);
        const double lp = ((double)sh_top[0][tid].val - mx) - log_z;
        const int64_t node = (int64_t)s * K + tid;
        a.cands[node] = sh_top[0][tid].id;
        write_norm_feat(a.feats + node * 5, lp, -log_z, tid, K, a);
    }
}

// Loads a 64x32 tile of X into transposed As[32][68] (float4 coalesced when in % 4 == 0)
__device__ __forceinline__ void load_x_tile(const float* x, int nb, int64_t in, int64_t m0, int64_t k0,
                                            float (&As)[32][68]) {
    const int tid = threadIdx.y * 8 + threadIdx.x;
    if ((in & 3) == 0 && k0 + 32 <= in) {
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const int idx = tid + q * 128, r = idx >> 3, c = (idx & 7) << 2;
            const float4 v =
                m0 + r < nb ? *reinterpret_cast<const float4*>(x + (m0 + r) * in + k0 + c) : make_float4(0, 0, 0, 0);
            As[c + 0][r] = v.x, As[c + 1][r] = v.y, As[c + 2][r] = v.z, As[c + 3][r] = v.w;
        }
        return;
    }
    for (int i = tid; i < 64 * 32; i += 128) {
        const int r = i >> 5, c = i & 31;
        As[c][r] = (m0 + r < nb && k0 + c < in) ? x[(m0 + r) * in + k0 + c] : 0.0f;
    }
}

// Loads a 32x32 F32 tile of W into transposed Bs[32][36] (float4 coalesced when in % 4 == 0)
__device__ __forceinline__ void load_w_f32(const Linear& L, int64_t n0, int64_t k0, int tid, float (&Bs)[32][36]) {
    const auto* wf = static_cast<const float*>(L.w);
    if ((L.in & 3) == 0 && k0 + 32 <= L.in) {
#pragma unroll
        for (int q = 0; q < 2; q++) {
            const int idx = tid + q * 128, r = idx >> 3, c = (idx & 7) << 2;
            const float4 v = n0 + r < L.out ? *reinterpret_cast<const float4*>(wf + (n0 + r) * L.in + k0 + c)
                                            : make_float4(0, 0, 0, 0);
            Bs[c + 0][r] = v.x, Bs[c + 1][r] = v.y, Bs[c + 2][r] = v.z, Bs[c + 3][r] = v.w;
        }
        return;
    }
    for (int i = tid; i < 32 * 32; i += 128) {
        const int r = i >> 5, c = i & 31;
        Bs[c][r] = (n0 + r < L.out && k0 + c < L.in) ? wf[(n0 + r) * L.in + k0 + c] : 0.0f;
    }
}

// Loads a 32x32 NVFP4 tile of W into transposed Bs[32][36] (128 threads = 32 rows x 2 sub-blocks x 2 halves)
__device__ __forceinline__ void load_w_nvfp4(const Linear& L, int64_t n0, int64_t k0, int tid, float (&Bs)[32][36]) {
    const int r = tid >> 2, g = tid & 3, sb_loc = g >> 1, h = g & 1;
    const int64_t row = n0 + r;
    const int c0 = sb_loc * 16 + h * 4;
    if (row >= L.out) {
        for (int j = 0; j < 4; j++) Bs[c0 + j][r] = 0.0f, Bs[c0 + j + 8][r] = 0.0f;
        return;
    }
    const int sb = (int)((k0 >> 4) & 2) + sb_loc;
    const int64_t row_bytes = (L.in / 64) * 36;
    const uint8_t* blk = static_cast<const uint8_t*>(L.w) + row * row_bytes + (k0 / 64) * 36;
    const float d = lc_ue4m3_half(blk[sb]);
    const uint8_t* qs = blk + 4 + sb * 8 + h * 4;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const uint8_t q = qs[j];
        Bs[c0 + j][r] = kFp4Doubled[q & 0x0F] * d;
        Bs[c0 + j + 8][r] = kFp4Doubled[q >> 4] * d;
    }
}

__device__ __forceinline__ void store_linear_tile(const LinearArgs& a, int64_t m0, int64_t n0,
                                                  const float (&acc)[4][4]) {
    const int mr = threadIdx.y * 4, nc = threadIdx.x * 4;
    float b[4];
#pragma unroll
    for (int j = 0; j < 4; j++) b[j] = (a.L.bias && n0 + nc + j < a.L.out) ? a.L.bias[n0 + nc + j] : 0.0f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int64_t row = m0 + mr + i;
        if (row >= a.nb) continue;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int64_t col = n0 + nc + j;
            if (col >= a.L.out) continue;
            float v = acc[i][j] * a.L.scale + b[j];
            if (a.silu) v = silu_f(v);
            if (a.add_res)
                a.y[row * a.L.out + col] += v;
            else
                a.y[row * a.L.out + col] = v;
        }
    }
}

// Register-tiled FP32 GEMM: Y[nb][out] = X[nb][in] * W[out][in]^T * scale + bias (optional SiLU, residual).
// Block (8, 16) = 128 threads computes BM=64 x BN=32, BK=32 (4x4 per thread, 13.3 KB LDS): all N <= 64 lattice
// nodes share a single read of each weight matrix (grid.y = 1).
__global__ void __launch_bounds__(128) k_lc_linear(LinearArgs a) {
    __shared__ __attribute__((aligned(16))) float As[32][68];
    __shared__ __attribute__((aligned(16))) float Bs[32][36];
    const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 8 + tx;
    const int64_t n0 = (int64_t)blockIdx.x * 32, m0 = (int64_t)blockIdx.y * 64;
    const int mr = ty * 4, nc = tx * 4;
    float acc[4][4] = {};
    for (int64_t k0 = 0; k0 < a.L.in; k0 += 32) {
        load_x_tile(a.x, a.nb, a.L.in, m0, k0, As);
        if (a.L.type == 0)
            load_w_f32(a.L, n0, k0, tid, Bs);
        else
            load_w_nvfp4(a.L, n0, k0, tid, Bs);
        __syncthreads();
        const int kend = (int)min<int64_t>(32, a.L.in - k0);
#pragma unroll 4
        for (int k = 0; k < kend; k++) {
            const float4 av = *reinterpret_cast<const float4*>(&As[k][mr]);
            const float4 bv = *reinterpret_cast<const float4*>(&Bs[k][nc]);
            acc[0][0] = fmaf(av.x, bv.x, acc[0][0]), acc[0][1] = fmaf(av.x, bv.y, acc[0][1]);
            acc[0][2] = fmaf(av.x, bv.z, acc[0][2]), acc[0][3] = fmaf(av.x, bv.w, acc[0][3]);
            acc[1][0] = fmaf(av.y, bv.x, acc[1][0]), acc[1][1] = fmaf(av.y, bv.y, acc[1][1]);
            acc[1][2] = fmaf(av.y, bv.z, acc[1][2]), acc[1][3] = fmaf(av.y, bv.w, acc[1][3]);
            acc[2][0] = fmaf(av.z, bv.x, acc[2][0]), acc[2][1] = fmaf(av.z, bv.y, acc[2][1]);
            acc[2][2] = fmaf(av.z, bv.z, acc[2][2]), acc[2][3] = fmaf(av.z, bv.w, acc[2][3]);
            acc[3][0] = fmaf(av.w, bv.x, acc[3][0]), acc[3][1] = fmaf(av.w, bv.y, acc[3][1]);
            acc[3][2] = fmaf(av.w, bv.z, acc[3][2]), acc[3][3] = fmaf(av.w, bv.w, acc[3][3]);
        }
        __syncthreads();
    }
    store_linear_tile(a, m0, n0, acc);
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
    __builtin_amdgcn_wave_barrier();
    float sum = 0.0f;
    for (int ki = lane; ki < a.nodes; ki += WAVE) {
        const float e = expf(sc[ki] - mx);
        sc[ki] = e;
        sum += e;
    }
    const float inv = 1.0f / wave_sum(sum);
    __builtin_amdgcn_wave_barrier();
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
}  // namespace tona::gpu::lc

#include "backends/hip/models/nemotron_h/lilicorr_wmma.h"

namespace tona::gpu::lc {

void launch_feat_pack(const FeatPackArgs& a, hipStream_t st) {
    const int64_t total = (int64_t)a.nb * a.n_taps * a.d;
    k_lc_feat_pack<<<(unsigned)((total + 255) / 256), 256, 0, st>>>(a);
}

void launch_topk_feat(const TopkArgs& a, hipStream_t st) {
    k_lc_topk_part<<<dim3((unsigned)a.slots, kTopkSplits), kTopkTpb, 0, st>>>(a);
    k_lc_topk_finish<<<(unsigned)a.slots, WAVE, 0, st>>>(a);
}

void launch_linear(const LinearArgs& a, hipStream_t st) {
    const dim3 grid((unsigned)((a.L.out + 31) / 32), (unsigned)((a.nb + 63) / 64));
#ifndef TONA_HIP_RDNA3
    static const bool use_wmma = env::integer("TONA_LC_WMMA", 1) != 0;
    if (use_wmma && a.L.type == 40 && a.nb >= 8) {
        k_lc_linear_wmma<true><<<grid, 128, 0, st>>>(a);
        return;
    }
    if (use_wmma && a.L.type == 0 && a.L.in >= 64 && a.nb >= 16) {
        k_lc_linear_wmma<false><<<grid, 128, 0, st>>>(a);
        return;
    }
#endif
    k_lc_linear<<<grid, dim3(8, 16), 0, st>>>(a);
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
