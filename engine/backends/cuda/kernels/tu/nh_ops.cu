// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Compiled-once TU for sigmoid router, squared-ReLU, latent MoE combine, and plain GQA HD=128 kernels (nh_ops.h).
#include "backends/cuda/kernels/nh_ops.h"

namespace tona::cuda::kern {

namespace {

__global__ void k_router_sigmoid_topk(SigmoidRouterArgs a) { nh_router_topk_token(a, blockIdx.x); }

// Fused ReLU^2 + Q8_1 quantization (bit-exact with k_relu_sq + k_quantize_x_q8). Grid: ((subs+3)/4, n_rows), blk=128.
__global__ void k_relu_sq_q8(ReluSqQ8Args a) {
    const int subs = a.k >> 5;
    const int sub = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int row = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (sub >= subs || row >= a.n_rows) return;
    const int64_t base = static_cast<int64_t>(row) * a.k + sub * 32;
    const float x = a.in[base + lane];
    const float v = (x > 0.0f) ? (x * x) : 0.0f;
    if (a.act_out) a.act_out[base + lane] = v;
    q8_quant_warp_sub(v, lane, a.xq + base, a.meta + static_cast<int64_t>(row) * subs + sub);
}

__global__ void k_add2_residual(float* __restrict__ dst, const float* __restrict__ a, const float* __restrict__ b,
                                int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += a[i] + b[i];
}

__global__ void k_relu_sq(const float* __restrict__ in, float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = in[i];
    out[i] = (v > 0.0f) ? (v * v) : 0.0f;
}

__global__ void k_relu_sq_to_f16(const float* __restrict__ in, __half* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = in[i];
    out[i] = __float2half_rn((v > 0.0f) ? (v * v) : 0.0f);
}

__global__ void k_latent_moe_combine(LatentCombineArgs a) {
    const int b = blockIdx.x;
    const int i = blockIdx.y * blockDim.x + threadIdx.x;
    if (i >= a.lat) return;
    const float* wb = a.exp_w + static_cast<int64_t>(b) * a.n_used;
    const int* tmap = a.tok_map ? (a.tok_map + static_cast<int64_t>(b) * a.n_used) : nullptr;
    const int64_t* cfix = a.cpu_fix ? (a.cpu_fix + static_cast<int64_t>(b) * a.lat) : nullptr;
    int64_t acc = cfix ? cfix[i] : 0;
    for (int k = 0; k < a.n_used; ++k) {
        const int widx = tmap ? tmap[k] : (b * a.n_used + k);
        if (widx >= 0) acc += det_to_fix(wb[k] * a.exp_down[static_cast<int64_t>(widx) * a.lat + i]);
    }
    a.y_lat[static_cast<int64_t>(b) * a.lat + i] = det_from_fix(acc);
}

__global__ void k_kv_store_plain(KvStorePlainArgs a) {
    const int kvh = blockIdx.x;
    const int b = blockIdx.y;
    const int pos = a.step->pos + b;
    const int64_t src_off = (static_cast<int64_t>(b) * a.n_kv + kvh) * a.hd;
    if (a.kv_row8 > 0) {
        if (threadIdx.x < a.hd / tona::kv8::kGroup) {
            const KvRowOut out{reinterpret_cast<uint8_t*>(a.kv_k), reinterpret_cast<uint8_t*>(a.kv_k_cold), a.kv_hot,
                               a.kv_row8};
            kv8_store_head(out.row(pos), a.k_in + src_off, a.v_in + src_off, {a.n_kv, a.hd, kvh}, threadIdx.x);
        }
        return;
    }
    const int64_t cell_elems = static_cast<int64_t>(a.n_kv) * a.hd;
    __half* kdst = kv_cell_ptr(a.kv_k, a.kv_k_cold, a.kv_hot, pos, cell_elems) + kvh * a.hd;
    __half* vdst = kv_cell_ptr(a.kv_v, a.kv_v_cold, a.kv_hot, pos, cell_elems) + kvh * a.hd;
    for (int i = threadIdx.x; i < a.hd; i += blockDim.x) {
        kdst[i] = __float2half_rn(a.k_in[src_off + i]);
        vdst[i] = __float2half_rn(a.v_in[src_off + i]);
    }
}

__device__ __forceinline__ void gqa_accum_row_4(const __half2* kh, const __half2* vh, const float (&qr)[4],
                                                float& m_max, float& l_sum, float (&acc)[4]) {
    float dot = 0.0f;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const float2 kf = __half22float2(kh[p]);
        dot = fmaf(qr[2 * p], kf.x, fmaf(qr[2 * p + 1], kf.y, dot));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
    float p = 0.0f;
    if (dot > m_max) {
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - dot);
        l_sum = l_sum * alpha + 1.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] *= alpha;
        m_max = dot;
        p = 1.0f;
    } else {
        p = expf(dot - m_max);
        l_sum += p;
    }
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const float2 vf = __half22float2(vh[q]);
        acc[2 * q] = fmaf(p, vf.x, acc[2 * q]);
        acc[2 * q + 1] = fmaf(p, vf.y, acc[2 * q + 1]);
    }
}

template <int TileC>
__global__ void k_gqa_split_128(AttnDecodeArgs a) {
    constexpr int HD = 128;
    const int split = blockIdx.x;
    const int kvh = blockIdx.y;
    const int b = blockIdx.z;
    const int group = a.n_head / a.n_kv;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int qh = kvh * group + warp;
    const int ctx_b = a.step->pos + b + 1;
    const int per_split = (ctx_b + a.splits - 1) / a.splits;
    const int c0 = split * per_split;
    const int c1 = min(ctx_b, c0 + per_split);
    const int64_t slot = (static_cast<int64_t>(b) * a.n_head + qh) * a.splits + split;
    if (c0 >= c1) {
        if (lane == 0) {
            a.part_ml[slot * 2] = -INFINITY;
            a.part_ml[slot * 2 + 1] = 0.0f;
        }
        return;
    }
    const float qscale = rsqrtf(128.0f);
    float qr[4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float* qptr = a.q + (static_cast<int64_t>(b) * a.n_head + qh) * HD + lane * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) qr[i] = qptr[i] * qscale;

    __shared__ __half s_k[TileC][HD];
    __shared__ __half s_v[TileC][HD];
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    for (int base = c0; base < c1; base += TileC) {
        const int cnt = min(TileC, c1 - base);
        stage_f16_tile<HD, TileC>(a, kvh, base, cnt, s_k, s_v);
        __syncthreads();
        for (int t = 0; t < cnt; ++t) {
            gqa_accum_row_4(reinterpret_cast<const __half2*>(&s_k[t][lane * 4]),
                            reinterpret_cast<const __half2*>(&s_v[t][lane * 4]), qr, m_max, l_sum, acc);
        }
        __syncthreads();
    }
    float* po = a.part_o + slot * HD + lane * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) po[i] = acc[i];
    if (lane == 0) {
        a.part_ml[slot * 2] = m_max;
        a.part_ml[slot * 2 + 1] = l_sum;
    }
}

__global__ void k_gqa_combine_128(AttnDecodeArgs a) {
    const int qh = blockIdx.x;
    const int b = blockIdx.y;
    const int i = threadIdx.x;
    if (i >= 128) return;
    const int64_t base = (static_cast<int64_t>(b) * a.n_head + qh) * a.splits;
    float gm = -INFINITY;
    for (int s = 0; s < a.splits; ++s) gm = fmaxf(gm, a.part_ml[(base + s) * 2]);
    float gl = 0.0f;
    float go = 0.0f;
    for (int s = 0; s < a.splits; ++s) {
        const float ms = a.part_ml[(base + s) * 2];
        const float ls = a.part_ml[(base + s) * 2 + 1];
        if (ls <= 0.0f) continue;
        const float w = expf(ms - gm);
        gl += ls * w;
        go = fmaf(a.part_o[(base + s) * 128 + i], w, go);
    }
    a.out[(static_cast<int64_t>(b) * a.n_head + qh) * 128 + i] = (gl > 0.0f) ? (go / gl) : 0.0f;
}

__global__ void k_gqa_plain_gen(AttnDecodeArgs a) {
    const int qh = blockIdx.x;
    const int b = blockIdx.y;
    const int lane = threadIdx.x;
    const int kvh = qh / (a.n_head / a.n_kv);
    const int ctx_b = a.step->pos + b + 1;
    const float qscale = rsqrtf(static_cast<float>(a.head_dim));
    const float* qp = a.q + (static_cast<int64_t>(b) * a.n_head + qh) * a.head_dim;
    float* op = a.out + (static_cast<int64_t>(b) * a.n_head + qh) * a.head_dim;
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    const KvRef kv = kv_ref_of(a, a.n_kv, a.head_dim);
    for (int i = lane; i < a.head_dim; i += 32) op[i] = 0.0f;
    for (int t = 0; t < ctx_b; ++t) {
        float dot = 0.0f;
        for (int i = lane; i < a.head_dim; i += 32) dot = fmaf(qp[i] * qscale, kv.load1(false, t, kvh, i), dot);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        float p = 0.0f;
        if (dot > m_max) {
            const float al = (m_max == -INFINITY) ? 0.0f : expf(m_max - dot);
            l_sum = l_sum * al + 1.0f;
            for (int i = lane; i < a.head_dim; i += 32) op[i] *= al;
            m_max = dot;
            p = 1.0f;
        } else {
            p = expf(dot - m_max);
            l_sum += p;
        }
        for (int i = lane; i < a.head_dim; i += 32) op[i] = fmaf(p, kv.load1(true, t, kvh, i), op[i]);
    }
    const float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (int i = lane; i < a.head_dim; i += 32) op[i] *= inv;
}

}  // namespace

void launch_router_sigmoid_topk(const SigmoidRouterArgs& a, int nb, cudaStream_t st) {
    k_router_sigmoid_topk<<<nb, 256, 0, st>>>(a);
}

void launch_relu_sq_q8(const ReluSqQ8Args& a, cudaStream_t st) {
    const int subs = a.k >> 5;
    k_relu_sq_q8<<<dim3((subs + 3) / 4, a.n_rows), 128, 0, st>>>(a);
}

void launch_add2_residual(float* dst, const float* a, const float* b, int n, cudaStream_t st) {
    k_add2_residual<<<(n + 255) / 256, 256, 0, st>>>(dst, a, b, n);
}

void launch_relu_sq(const float* in, float* out, int n, cudaStream_t st) {
    k_relu_sq<<<(n + 255) / 256, 256, 0, st>>>(in, out, n);
}

void launch_relu_sq_to_f16(const float* in, __half* out, int n, cudaStream_t st) {
    k_relu_sq_to_f16<<<(n + 255) / 256, 256, 0, st>>>(in, out, n);
}

void launch_latent_moe_combine(const LatentCombineArgs& a, int nb, cudaStream_t st) {
    k_latent_moe_combine<<<dim3(nb, (a.lat + 255) / 256), 256, 0, st>>>(a);
}

void launch_kv_store_plain(const KvStorePlainArgs& a, int nb, cudaStream_t st) {
    k_kv_store_plain<<<dim3(a.n_kv, nb), 128, 0, st>>>(a);
}

void launch_gqa_split_128(const AttnDecodeArgs& a, int nb, cudaStream_t st) {
    k_gqa_split_128<16><<<dim3(a.splits, a.n_kv, nb), (a.n_head / a.n_kv) * 32, 0, st>>>(a);
}

void launch_gqa_combine_128(const AttnDecodeArgs& a, int nb, cudaStream_t st) {
    k_gqa_combine_128<<<dim3(a.n_head, nb), 128, 0, st>>>(a);
}

void launch_gqa_plain_gen(const AttnDecodeArgs& a, int nb, cudaStream_t st) {
    k_gqa_plain_gen<<<dim3(a.n_head, nb), 32, 0, st>>>(a);
}

}  // namespace tona::cuda::kern
