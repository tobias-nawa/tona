// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <cmath>

#include "backends/hip/kernels/ops.h"
#include "backends/hip/kernels/ops_dev.h"
#include "backends/hip/kernels/yarn_dev.h"

namespace tona::gpu::ops {

namespace {

__device__ void rope_dev(float* x, int n_rot, int64_t pos, float base) {
    // one thread per pair; the caller synchronizes
    const int half = n_rot / 2;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float c, s;
        rope_cs(i, n_rot, pos, base, c, s);
        const float x0 = x[i], x1 = x[i + half];
        x[i] = x0 * c - x1 * s;
        x[i + half] = x0 * s + x1 * c;
    }
}

__global__ void k_rms_norm_groups(const float* x, const float* w, float* out, int d, float eps) {
    const float* xg = x + (int64_t)blockIdx.x * d;
    float ss = 0;
    for (int i = threadIdx.x; i < d; i += blockDim.x) ss += xg[i] * xg[i];
    const float scale = rsqrtf(block_sum(ss) / d + eps);
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        const int64_t j = (int64_t)blockIdx.x * d + i;
        out[j] = xg[i] * scale * (w ? w[j] : 1.0f);
    }
}

__global__ void k_silu_scale(float* v, int n, float scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) v[i] = silu_f(v[i] * scale);
}

__global__ void k_qsa_split(const float* qfull, float* q, float* gate, int hd) {
    const int h = blockIdx.x;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        q[h * hd + i] = qfull[h * 2 * hd + i];
        gate[h * hd + i] = qfull[h * 2 * hd + hd + i];
    }
}

// Arguments of k_head_norm_rope: the wrapper's HeadNormRopeArgs without heads (the grid size)
struct HeadNormRopeKernelArgs {
    float* x;
    const float* w;
    int hd, n_rot;
    int64_t pos;
    float base, eps;
};

__global__ void k_head_norm_rope(HeadNormRopeKernelArgs a) {
    const int hd = a.hd;
    float* h = a.x + (int64_t)blockIdx.x * hd;
    float ss = 0;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) ss += h[i] * h[i];
    const float scale = rsqrtf(block_sum(ss) / hd + a.eps);
    for (int i = threadIdx.x; i < hd; i += blockDim.x) h[i] = h[i] * scale * a.w[i];
    __syncthreads();
    rope_dev(h, a.n_rot, a.pos, a.base);
}

// spill-limit: ops::k_idx_pool vgpr=0 sgpr=2 scratch=0: one scalar register of the pooling loop spills
__global__ void k_idx_pool(IdxPoolArgs a) {
    __shared__ float buf[1024];
    const int dim = a.dim, blk = a.blk;
    float ss = 0;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float m = 0;
        for (int r = 0; r < blk; r++) m += a.raw[(a.first + r) * dim + i];
        m *= 1.0f / blk;
        buf[i] = m;
        ss += m * m;
    }
    const float scale = rsqrtf(block_sum(ss) / dim + a.eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) buf[i] = buf[i] * scale * a.w[i];
    __syncthreads();
    rope_dev(buf, a.n_rot, a.first, a.base);
    __syncthreads();
    for (int i = threadIdx.x; i < dim; i += blockDim.x) a.out[i] = buf[i];
}

// One wave per block b
__global__ void k_idx_score(const float* q, const float* pool, float* score, int heads, int dim, int64_t n_pool) {
    const int64_t b = (int64_t)blockIdx.x * (blockDim.x / WAVE) + threadIdx.x / WAVE;
    const int lane = threadIdx.x % WAVE;
    if (b >= n_pool) return;
    float total = 0;
    for (int h = 0; h < heads; h++) {
        float dot = 0;
        for (int i = lane; i < dim; i += WAVE) dot += q[h * dim + i] * pool[b * dim + i];
        for (int off = WAVE / 2; off > 0; off /= 2) dot += __shfl_xor(dot, off, WAVE);
        total += fmaxf(dot, 0.0f);
    }
    if (lane == 0) score[b] = total * rsqrtf((float)dim);
}

// One block per Q head; at most 4096 cells (QSA selects at most 2051)
__global__ void k_attention(AttentionArgs a) {
    __shared__ float sc[4096];
    __shared__ float qh[512];
    const int hd = a.hd, nkv = a.nkv, n_cells = a.n_cells;
    const int h = blockIdx.x, kvh = h / (a.nh / nkv);
    for (int i = threadIdx.x; i < hd; i += blockDim.x) qh[i] = a.q[h * hd + i];
    __syncthreads();
    // One wave per cell for the dot product
    const int wv = threadIdx.x / WAVE, lane = threadIdx.x % WAVE, nw = blockDim.x / WAVE;
    for (int c = wv; c < n_cells; c += nw) {
        const int64_t cell = a.cells ? a.cells[c] : c;
        const float* kc = a.K + (cell * nkv + kvh) * hd;
        float dot = 0;
        for (int i = lane; i < hd; i += WAVE) dot += qh[i] * kc[i];
        for (int off = WAVE / 2; off > 0; off /= 2) dot += __shfl_xor(dot, off, WAVE);
        if (lane == 0) sc[c] = dot * a.scale;
    }
    __syncthreads();
    float mx = -INFINITY;
    for (int c = threadIdx.x; c < n_cells; c += blockDim.x) mx = fmaxf(mx, sc[c]);
    mx = block_max(mx);
    float sum = 0;
    for (int c = threadIdx.x; c < n_cells; c += blockDim.x) {
        const float e = __expf(sc[c] - mx);
        sc[c] = e;
        sum += e;
    }
    sum = block_sum(sum);
    __syncthreads();
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        float acc = 0;
        for (int c = 0; c < n_cells; c++) {
            const int64_t cell = a.cells ? a.cells[c] : c;
            acc += sc[c] * a.V[(cell * nkv + kvh) * hd + i];
        }
        a.o[h * hd + i] = acc / sum;
    }
}

__global__ void k_mul_sigmoid(float* x, const float* g, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= sigm(g[i]);
}
__global__ void k_silu_mul(float* g, const float* u, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) g[i] = silu_f(g[i]) * u[i];
}
__global__ void k_axpy(float* y, const float* x, float w, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += w * x[i];
}
__global__ void k_axpy_sigmoid(float* y, const float* x, const float* gate, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += sigm(*gate) * x[i];
}

}  // namespace

void rms_norm_groups(const RmsNormArgs& a, hipStream_t s) {
    hipLaunchKernelGGL(k_rms_norm_groups, dim3(a.groups), dim3(256), 0, s, a.x, a.w, a.out, a.d, a.eps);
}
void silu_scale(float* v, int n, float scale, hipStream_t s) {
    hipLaunchKernelGGL(k_silu_scale, dim3(blocks(n)), dim3(256), 0, s, v, n, scale);
}
void qsa_split(const float* qfull, float* q, float* gate, int heads, int hd, hipStream_t s) {
    hipLaunchKernelGGL(k_qsa_split, dim3(heads), dim3(256), 0, s, qfull, q, gate, hd);
}
void set_yarn(const rope::YarnTable& t) { upload_yarn(t); }
void check_yarn(const rope::YarnTable& t) { gpu::check_yarn(t, "ops.hip"); }
void head_norm_rope(const HeadNormRopeArgs& a, hipStream_t s) {
    const HeadNormRopeKernelArgs p{a.x, a.w, a.hd, a.n_rot, a.pos, a.base, a.eps};
    hipLaunchKernelGGL(k_head_norm_rope, dim3(a.heads), dim3(256), 0, s, p);
}
void idx_pool(const IdxPoolArgs& a, hipStream_t s) { hipLaunchKernelGGL(k_idx_pool, dim3(1), dim3(128), 0, s, a); }
void idx_score(const IdxScoreArgs& a, hipStream_t s) {
    hipLaunchKernelGGL(k_idx_score, dim3((unsigned)((a.n_pool + 7) / 8)), dim3(256), 0, s, a.q, a.pool, a.score,
                       a.heads, a.dim, a.n_pool);
}
void attention(const AttentionArgs& a, hipStream_t s) {
    hipLaunchKernelGGL(k_attention, dim3(a.nh), dim3(256), 0, s, a);
}
void mul_sigmoid(float* x, const float* g, int n, hipStream_t s) {
    hipLaunchKernelGGL(k_mul_sigmoid, dim3(blocks(n)), dim3(256), 0, s, x, g, n);
}
void silu_mul(float* g, const float* u, int n, hipStream_t s) {
    hipLaunchKernelGGL(k_silu_mul, dim3(blocks(n)), dim3(256), 0, s, g, u, n);
}
void axpy(float* y, const float* x, float w, int n, hipStream_t s) {
    hipLaunchKernelGGL(k_axpy, dim3(blocks(n)), dim3(256), 0, s, y, x, w, n);
}
void axpy_sigmoid(float* y, const float* x, const float* gate, int n, hipStream_t s) {
    hipLaunchKernelGGL(k_axpy_sigmoid, dim3(blocks(n)), dim3(256), 0, s, y, x, gate, n);
}

}  // namespace tona::gpu::ops
