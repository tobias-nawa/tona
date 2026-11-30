// Inkling attention for wide passes on tensor cores (FlashAttention-2 style, mma.sync m16n8k16, F16 in, F32 out):
// a block takes one query head and 64 consecutive queries and walks the keys in tiles of 32. The rank-16 relative bias
// is a second small GEMM per tile: R (64 x 16) times the bias rows of the 96 distances the tile spans gives a
// Toeplitz band, from which every score reads its distance. The sink is the start of the online softmax (maximum 0,
// sum 1: a key of logit 0 without a value). The result of a token may differ from the narrow kernel in the last bits
// (F16 products, other summation order); the narrow passes (up to 8 tokens) keep their own kernel and stay
// bit-identical.
#pragma once
#include "backend/cuda/kernels/ik_attn.h"
#include "backend/cuda/kernels/nh_fattn_128.h"

namespace tona::cuda {

constexpr int kIkTcQ = 64;       // queries per block
constexpr int kIkTcKeys = 32;    // keys per tile
constexpr int kIkTcBand = 96;    // distances a tile spans: kIkTcQ + kIkTcKeys
constexpr int kIkTcStride = 49;  // floats per row of the bias band of a warp (odd: fewer bank conflicts)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

struct IkTcSmem {
    __half q[kIkTcQ * 128], kv[kIkTcKeys * 128], rb[kIkTcBand * 16], r[kIkTcQ * 16];
    float band[4][16 * kIkTcStride];
};

// Q (scaled by 1/sqrt(hd) * log2 e) and R as F16 tiles; rows past the call stay zero
__device__ inline void ik_tc_load_q(const IkAttnArgs& a, int q_base, int h, IkTcSmem& s) {
    constexpr float kScaleLog2 = 0.08838834764831845f * 1.4426950408889634f;
    for (int idx = threadIdx.x; idx < kIkTcQ * 16; idx += 128) {
        const int r = idx >> 4, c8 = (idx & 15) << 3, qi = q_base + r;
        uint4 v{0, 0, 0, 0};
        if (qi < a.n_tok) {
            const float* qp = a.q + ((int64_t)qi * a.n_head + h) * 128 + c8;
            const float4 f0 = reinterpret_cast<const float4*>(qp)[0], f1 = reinterpret_cast<const float4*>(qp)[1];
            v.x = kern::tc_pack_h2(f0.x * kScaleLog2, f0.y * kScaleLog2);
            v.y = kern::tc_pack_h2(f0.z * kScaleLog2, f0.w * kScaleLog2);
            v.z = kern::tc_pack_h2(f1.x * kScaleLog2, f1.y * kScaleLog2);
            v.w = kern::tc_pack_h2(f1.z * kScaleLog2, f1.w * kScaleLog2);
        }
        *reinterpret_cast<uint4*>(&s.q[kern::tc_swz128(r, c8)]) = v;
    }
    for (int idx = threadIdx.x; idx < kIkTcQ * 16; idx += 128) {
        const int r = idx >> 4, qi = q_base + r;
        s.r[idx] = qi < a.n_tok ? __float2half(a.r[((int64_t)qi * a.n_head + h) * 16 + (idx & 15)]) : __half(0);
    }
}

// The keys [kv_base, kv_base + cnt) of the head kvh from the (ring) cache into a swizzled tile; rows past cnt are zero
__device__ inline void ik_tc_load_kv(const IkAttnArgs& a, const uint16_t* cache, int64_t kv_base, int cnt, int kvh,
                                     __half* tile) {
    for (int idx = threadIdx.x; idx < kIkTcKeys * 16; idx += 128) {
        const int r = idx >> 4, c8 = (idx & 15) << 3;
        uint4 v{0, 0, 0, 0};
        if (r < cnt) {
            const int64_t slot = ik_slot(a, kv_base + r);
            v = *reinterpret_cast<const uint4*>(cache + (slot * a.n_head_kv + kvh) * 128 + c8);
        }
        *reinterpret_cast<uint4*>(&tile[kern::tc_swz128(r, c8)]) = v;
    }
}

// Bias rows of the distances base_d - 31 + j, j < 96, as F16 (zero past the extent and below 0: masked anyway)
__device__ inline void ik_tc_load_rb(const IkAttnArgs& a, int64_t base_d, __half* rb) {
    for (int idx = threadIdx.x; idx < kIkTcBand * 4; idx += 128) {
        const int j = idx >> 2, i4 = (idx & 3) << 2;
        const int64_t dist = base_d - 31 + j;
        float4 f{0, 0, 0, 0};
        if (dist >= 0 && dist < a.extent) f = *reinterpret_cast<const float4*>(a.rel_bias + dist * 16 + i4);
        *reinterpret_cast<uint2*>(&rb[j * 16 + i4]) =
            make_uint2(kern::tc_pack_h2(f.x, f.y), kern::tc_pack_h2(f.z, f.w));
    }
}

// The bias band of a warp: rows = its 16 queries, columns = the 48 distances from base_d - 31 + 16 * warp
__device__ inline void ik_tc_band(const uint32_t (&ra)[4], const IkTcSmem& s, float* band, int warp, int lane) {
    const int gid = lane >> 2, tid = lane & 3;
#pragma unroll
    for (int nt = 0; nt < 6; ++nt) {
        uint32_t bf[2];
        kern::tc_ldm_x2(bf,
                        kern::tc_smem_u32(&s.rb[(warp * 16 + nt * 8 + (lane & 7)) * 16 + (((lane >> 3) & 1) << 3)]));
        float c[4] = {0, 0, 0, 0};
        kern::tc_mma_m16n8k16(c, ra, bf);
        const int col = nt * 8 + tid * 2;
        band[gid * kIkTcStride + col] = c[0];
        band[gid * kIkTcStride + col + 1] = c[1];
        band[(gid + 8) * kIkTcStride + col] = c[2];
        band[(gid + 8) * kIkTcStride + col + 1] = c[3];
    }
    __syncwarp();
}

struct IkTcRows {
    int64_t qp[2];  // position of the two query rows of this lane
    float sink[2];  // sink * log2 e
};

// Scores (log2 domain) plus bias, minus sink, with causal and window mask
__device__ inline void ik_tc_scores(const IkAttnArgs& a, const float* band, const IkTcRows& rw, int64_t kv_base,
                                    int lane, float (&sc)[4][4]) {
    const int gid = lane >> 2, tid = lane & 3;
    constexpr float kLog2e = 1.4426950408889634f;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int r = gid + ((e >> 1) << 3), c = nt * 8 + tid * 2 + (e & 1);
            const int64_t kp = kv_base + c, qp = rw.qp[e >> 1];
            const bool dead = kp > qp || (a.window && kp < qp - a.window + 1);
            sc[nt][e] = dead ? -INFINITY : sc[nt][e] + band[r * kIkTcStride + (r - c + 31)] * kLog2e - rw.sink[e >> 1];
        }
}

static __global__ void __launch_bounds__(128, 2) k_ik_attn_tc(IkAttnArgs a) {
    __shared__ IkTcSmem s;
    const int h = blockIdx.x, q_base = blockIdx.y * kIkTcQ, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tid = lane & 3, kvh = h / (a.n_head / a.n_head_kv);
    const int64_t pos0 = a.pos_dev ? *a.pos_dev : a.pos0;
    ik_tc_load_q(a, q_base, h, s);
    __syncthreads();
    uint32_t ra[4];
    kern::tc_ldm_x4(ra, kern::tc_smem_u32(&s.r[(warp * 16 + (lane & 15)) * 16 + ((lane >> 4) << 3)]));
    IkTcRows rw;
    for (int i = 0; i < 2; ++i) {
        const int qi = q_base + warp * 16 + gid + i * 8;
        rw.qp[i] = pos0 + qi;
        rw.sink[i] = qi < a.n_tok ? a.sink[(int64_t)qi * a.n_head + h] * 1.4426950408889634f : 0.0f;
    }
    float o[16][4] = {};
    float m_max[2] = {0.0f, 0.0f}, l_sum[2] = {1.0f, 1.0f};  // the sink: logit 0, weight 1, no value
    const int64_t lo_q = pos0 + q_base, hi_q = pos0 + min(a.n_tok, q_base + kIkTcQ) - 1;
    const int64_t kv_start = a.window ? (lo_q - a.window + 1 > 0 ? lo_q - a.window + 1 : 0) : 0, kv_end = hi_q + 1;
    for (int64_t kv_base = kv_start; kv_base < kv_end; kv_base += kIkTcKeys) {
        const int cnt = (int)(kv_end - kv_base < kIkTcKeys ? kv_end - kv_base : kIkTcKeys);
        ik_tc_load_kv(a, a.kc, kv_base, cnt, kvh, s.kv);
        ik_tc_load_rb(a, lo_q - kv_base, s.rb);
        __syncthreads();
        float sc[4][4];
        kern::tc_qk_gemm_128(s.q, s.kv, warp, lane, sc);
        ik_tc_band(ra, s, s.band[warp], warp, lane);
        __syncthreads();
        ik_tc_load_kv(a, a.vc, kv_base, cnt, kvh, s.kv);
        ik_tc_scores(a, s.band[warp], rw, kv_base, lane, sc);
        uint32_t p_frag[2][4];
        kern::tc_softmax_pack_128(sc, m_max, l_sum, o, p_frag);
        __syncthreads();
        kern::tc_pv_gemm_128(p_frag, s.kv, lane, o);
        __syncthreads();
    }
    for (int i = 0; i < 2; ++i) {
        const int qi = q_base + warp * 16 + gid + i * 8;
        if (qi >= a.n_tok) continue;
        const float inv = 1.0f / l_sum[i];
        const int64_t row = ((int64_t)qi * a.n_head + h) * 128;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int d = dt * 8 + tid * 2 + j;
                float res = o[dt][i * 2 + j] * inv;
                if (a.gate) res *= 1.0f / (1.0f + expf(-a.gate[row + d]));
                a.out[row + d] = res;
            }
    }
}

#else

static __global__ void k_ik_attn_tc(IkAttnArgs) {}

#endif

// Wide passes: head dim 128 and rel 16 (the model's), one kernel, no split buffers. Fused quantization is not offered.
inline void launch_ik_attention_tc(const IkAttnArgs& a, cudaStream_t s) {
    k_ik_attn_tc<<<dim3(a.n_head, (a.n_tok + kIkTcQ - 1) / kIkTcQ), 128, 0, s>>>(a);
}

}  // namespace tona::cuda
