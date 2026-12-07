// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Prefill kernels for the residual streams (hyper-connections) and the gated residual: broadcast, norm, mix, combine,
// conversions and the ring store.
#include "backends/hip/kernels/prefill_dev.h"
#include "backends/hip/kernels/prefill_kernels.h"
#include "backends/hip/kernels/prefill_split.h"

namespace tona::gpu {

namespace {

__global__ void k_bcast(BcastArgs a) {
    const auto& [e, R, n, hc, d] = a;
    const int64_t i = (int64_t)blockIdx.x * TPB + threadIdx.x, nd = (int64_t)hc * d;
    if (i >= n * nd) return;
    R[i] = e[i / nd * 2 * d + i % nd % d];
}

using half4v = _Float16 __attribute__((ext_vector_type(4)));

struct HcNormCachedArgs {
    float* r;
    const float* yt;
    const float* inj;
    const float* w;
    _Float16* xn;
    float* sc;
    int d;
    float eps;
};

template <bool Combine, int MAX_Q>
__device__ __forceinline__ float hc_norm16_load_stream(float* rg, const float (&yv)[MAX_Q], float f, int d,
                                                       float (&vg)[MAX_Q]) {
    const int tid = threadIdx.x, nq = (d + TPB - 1) / TPB;
    float ss = 0;
#pragma unroll
    for (int q = 0; q < MAX_Q; q++) {
        const int i = tid + q * TPB;
        if (q < nq && i < d) {
            float val = rg[i];
            if constexpr (Combine) {
                val += yv[q] * f;
                rg[i] = val;
            }
            vg[q] = val;
            ss += val * val;
        }
    }
    return wave_sum(ss);
}

// Cached register path for hc == 4 and d <= 2560 (10 floats/stream/thread): reads R once instead of twice, in the
// exact same strided lane order (i = tid + q * TPB) so every reduction and output bit is identical.
template <bool Combine>
__device__ __forceinline__ void hc_norm16_cached(const HcNormCachedArgs& a) {
    constexpr int MAX_Q = 10;
    __shared__ float red[TPB / WAVE][4], s[4];
    const int tid = threadIdx.x, lane = tid % WAVE, wv = tid / WAVE;
    const int d = a.d, nq = (d + TPB - 1) / TPB;
    float yv[MAX_Q];
    if constexpr (Combine) {
#pragma unroll
        for (int q = 0; q < MAX_Q; q++)
            if (const int i = tid + q * TPB; q < nq && i < d) yv[q] = a.yt[i];
    }
    float v[4][MAX_Q];
#pragma unroll
    for (int g = 0; g < 4; g++) {
        const float f = Combine ? 2.0f * sigm(a.inj[g] * 0.25f) : 0.0f;
        const float ss = hc_norm16_load_stream<Combine, MAX_Q>(a.r + g * d, yv, f, d, v[g]);
        if (lane == 0) red[wv][g] = ss;
    }
    __syncthreads();
    if (tid < 4) {
        float tt = 0;
        for (int i = 0; i < TPB / WAVE; i++) tt += red[i][tid];
        s[tid] = rsqrtf(tt / d + a.eps);
        a.sc[tid] = s[tid];
    }
    __syncthreads();
#pragma unroll
    for (int g = 0; g < 4; g++) {
        const float sg = s[g];
#pragma unroll
        for (int q = 0; q < MAX_Q; q++) {
            const int i = tid + q * TPB;
            if (q < nq && i < d) a.xn[g * d + i] = (_Float16)(v[g][q] * sg * a.w[g * d + i]);
        }
    }
}

__global__ void k_pack_inj4(const _Float16* src, _Float16* dst, int cols) {
    const int c = blockIdx.x * TPB + threadIdx.x;
    if (c >= cols) return;
    const half4v h = {src[c], src[cols + c], src[2 * cols + c], src[3 * cols + c]};
    *reinterpret_cast<half4v*>(dst + (int64_t)c * 4) = h;
}

__device__ __forceinline__ void acc_inj4(float (&ia)[4], float x, const half4v& w) {
    ia[0] = fmaf(x, (float)w[0], ia[0]);
    ia[1] = fmaf(x, (float)w[1], ia[1]);
    ia[2] = fmaf(x, (float)w[2], ia[2]);
    ia[3] = fmaf(x, (float)w[3], ia[3]);
}

__device__ __forceinline__ uint32_t pack_fp8x4(const float4& v, float inv) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__)
    (void)v;
    (void)inv;
    return 0;
#else
    int p = __builtin_amdgcn_cvt_pk_fp8_f32(v.x * inv, v.y * inv, 0, false);
    p = __builtin_amdgcn_cvt_pk_fp8_f32(v.z * inv, v.w * inv, p, true);
    return (uint32_t)p;
#endif
}

template <bool Combine, int MAX_Q4>
__device__ __forceinline__ float norm_fp8_load_stream(float4* rg, const float4 (&yv)[MAX_Q4], float f, int d4,
                                                      float4 (&vg)[MAX_Q4]) {
    const int tid = threadIdx.x, nq = (d4 + TPB - 1) / TPB;
    float ss = 0;
#pragma unroll
    for (int q = 0; q < MAX_Q4; q++) {
        const int i4 = tid + q * TPB;
        if (q < nq && i4 < d4) {
            float4 val = rg[i4];
            if constexpr (Combine) {
                val.x += yv[q].x * f, val.y += yv[q].y * f, val.z += yv[q].z * f, val.w += yv[q].w * f;
                rg[i4] = val;
            }
            vg[q] = val;
            ss += val.x * val.x + val.y * val.y + val.z * val.z + val.w * val.w;
        }
    }
    return wave_sum(ss);
}

template <int MAX_Q4>
__device__ __forceinline__ float norm_fp8_scale_stream(float4 (&vg)[MAX_Q4], const float4* wg, float sg, int d4,
                                                       const half4v* wi4_g, float (&ia)[4]) {
    const int tid = threadIdx.x, nq = (d4 + TPB - 1) / TPB;
    float mx = 0;
#pragma unroll
    for (int q = 0; q < MAX_Q4; q++) {
        const int i4 = tid + q * TPB;
        if (q < nq && i4 < d4) {
            const float4 ww = wg[i4];
            const float4 x = {vg[q].x * sg * ww.x, vg[q].y * sg * ww.y, vg[q].z * sg * ww.z, vg[q].w * sg * ww.w};
            vg[q] = x;
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w))));
            if (wi4_g) {
                const int c0 = i4 * 4;
                acc_inj4(ia, x.x, wi4_g[c0 + 0]);
                acc_inj4(ia, x.y, wi4_g[c0 + 1]);
                acc_inj4(ia, x.z, wi4_g[c0 + 2]);
                acc_inj4(ia, x.w, wi4_g[c0 + 3]);
            }
        }
    }
    return mx;
}

template <int MAX_Q4>
__device__ __forceinline__ void norm_fp8_store_x8(uint32_t* x8_4, const float4 (&v)[4][MAX_Q4], float inv8, int d4) {
    const int tid = threadIdx.x, nq = (d4 + TPB - 1) / TPB;
#pragma unroll
    for (int g = 0; g < 4; g++) {
#pragma unroll
        for (int q = 0; q < MAX_Q4; q++) {
            const int i4 = tid + q * TPB;
            if (q < nq && i4 < d4) x8_4[g * d4 + i4] = pack_fp8x4(v[g][q], inv8);
        }
    }
}

__device__ __forceinline__ float norm_fp8_reduce(float mx, const float (&ia)[4], bool has_inj,
                                                 float (&red)[TPB / WAVE][5], const NormFp8InjArgs& a, int t) {
    const int tid = threadIdx.x, lane = tid % WAVE, wv = tid / WAVE;
    __shared__ float inv8_sh;
    mx = wave_max(mx);
    if (lane == 0) red[wv][4] = mx;
    if (has_inj) {
#pragma unroll
        for (int r = 0; r < 4; r++) {
            const float ws = wave_sum(ia[r]);
            if (lane == 0) red[wv][r] = ws;
        }
    }
    __syncthreads();
    if (tid == 0) {
        float m = 0;
        for (int i = 0; i < TPB / WAVE; i++) m = fmaxf(m, red[i][4]);
        const float sc8 = m > 0 ? m / 448.0f : 1.0f;
        a.sx[t] = sc8;
        inv8_sh = 1.0f / sc8;
    }
    if (has_inj && tid < 4) {
        float tt = 0;
        for (int i = 0; i < TPB / WAVE; i++) tt += red[i][tid];
        a.inj_out[t * 4 + tid] = tt;
    }
    __syncthreads();
    return inv8_sh;
}

// Vectorized float4 fused (combine +) RMSNorm + E4M3 FP8 quantize + 4-row inject dot for hc == 4, d <= 3072, d % 4 ==
// 0. Eliminates writing X.xn16 (17.2 GB) and the standalone k_to_fp8 pass (106 ms), while reading winj4 as 64-bit
// half4.
template <bool Combine>
__global__ void __launch_bounds__(TPB) k_norm_fp8_inj(NormFp8InjArgs a) {
    constexpr int MAX_Q4 = 3;  // 3 * 256 * 4 = 3072 floats/stream
    __shared__ float red[TPB / WAVE][5], s[4];
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid % WAVE, wv = tid / WAVE;
    const int d = a.d, d4 = d >> 2, nq = (d4 + TPB - 1) / TPB;
    const int64_t nd = (int64_t)4 * d;
    float4* r4 = reinterpret_cast<float4*>(a.R + t * nd);
    const float4* w4 = reinterpret_cast<const float4*>(a.w);
    float4 yv[MAX_Q4];
    if constexpr (Combine) {
        const float4* y4 = reinterpret_cast<const float4*>(a.y + (int64_t)t * d);
#pragma unroll
        for (int q = 0; q < MAX_Q4; q++)
            if (const int i4 = tid + q * TPB; q < nq && i4 < d4) yv[q] = y4[i4];
    }
    float4 v[4][MAX_Q4];
#pragma unroll
    for (int g = 0; g < 4; g++) {
        const float f = Combine ? 2.0f * sigm(a.inj_in[t * 4 + g] * 0.25f) : 0.0f;
        const float ss = norm_fp8_load_stream<Combine, MAX_Q4>(r4 + g * d4, yv, f, d4, v[g]);
        if (lane == 0) red[wv][g] = ss;
    }
    __syncthreads();
    if (tid < 4) {
        float tt = 0;
        for (int i = 0; i < TPB / WAVE; i++) tt += red[i][tid];
        s[tid] = rsqrtf(tt / d + a.eps);
        a.sc[t * 4 + tid] = s[tid];
    }
    __syncthreads();
    float mx = 0, ia[4] = {};
    const half4v* wi4 = a.winj4 ? reinterpret_cast<const half4v*>(a.winj4) : nullptr;
#pragma unroll
    for (int g = 0; g < 4; g++) {
        const half4v* wi4_g = wi4 ? wi4 + g * d : nullptr;
        mx = fmaxf(mx, norm_fp8_scale_stream<MAX_Q4>(v[g], w4 + g * d4, s[g], d4, wi4_g, ia));
    }
    const float inv8 = norm_fp8_reduce(mx, ia, wi4 != nullptr, red, a, t);
    norm_fp8_store_x8<MAX_Q4>(reinterpret_cast<uint32_t*>(a.x8 + t * nd), v, inv8, d4);
}

__global__ void __launch_bounds__(TPB) k_norm16(Norm16Args a) {
    const auto& [R, w, xn, sc, hc, d, eps] = a;
    const int t = blockIdx.x;
    const int64_t nd = (int64_t)hc * d;
    if (hc == 4 && d <= 2560) {
        hc_norm16_cached<false>({const_cast<float*>(R + t * nd), nullptr, nullptr, w, xn + t * nd, sc + t * 4, d, eps});
        return;
    }
    __shared__ float red[TPB / WAVE][4], s[4];
    const int lane = threadIdx.x % WAVE, wv = threadIdx.x / WAVE;
    const float* r = R + t * nd;
    for (int g = 0; g < hc; g++) {
        float ss = 0;
        for (int i = threadIdx.x; i < d; i += TPB) ss += r[g * d + i] * r[g * d + i];
        ss = wave_sum(ss);
        if (lane == 0) red[wv][g] = ss;
    }
    __syncthreads();
    if ((int)threadIdx.x < hc) {
        float tt = 0;
        for (int i = 0; i < TPB / WAVE; i++) tt += red[i][threadIdx.x];
        s[threadIdx.x] = rsqrtf(tt / d + eps);
        sc[t * 4 + threadIdx.x] = s[threadIdx.x];
    }
    __syncthreads();
    for (int64_t j = threadIdx.x; j < nd; j += TPB) xn[t * nd + j] = (_Float16)(r[j] * s[j / d] * w[j]);
}

__global__ void __launch_bounds__(TPB) k_mtp_in16(MtpIn16Args a) {
    const auto& [e, R, hfirst, wn_e, wn_h, x16, t0, hc, d, eps] = a;
    __shared__ float red[TPB / WAVE];
    const int k = blockIdx.x, i = k / hc, g = k % hc, t = t0 + i;
    const int64_t hcd = (int64_t)hc * d;
    const float* eb = e + (int64_t)i * d;
    const float* hb = t == 0 ? (hfirst ? hfirst + (int64_t)g * d : nullptr) : R + (t - 1) * hcd + (int64_t)g * d;
    float se = 0, sh = 0;
    for (int j = threadIdx.x; j < d; j += TPB) se += eb[j] * eb[j], sh += hb ? hb[j] * hb[j] : 0.0f;
    const float fe = rsqrtf(block_sum256(se, red) / d + eps), fh = rsqrtf(block_sum256(sh, red) / d + eps);
    _Float16* o = x16 + (int64_t)k * 2 * d;
    for (int j = threadIdx.x; j < d; j += TPB) {
        o[j] = (_Float16)(eb[j] * fe * wn_e[j]);
        o[d + j] = (_Float16)(hb ? hb[j] * fh * wn_h[(int64_t)g * d + j] : 0.0f);
    }
}

// Saves reading R from VRAM for the norm: the R just written stays in registers for hc == 4, d <= 2560
__global__ void __launch_bounds__(TPB) k_combine_norm16(CombineNorm16Args a) {
    const auto& [R, y, inj, w, xn, sc, hc, d, eps] = a;
    const int t = blockIdx.x;
    const int64_t nd = (int64_t)hc * d;
    if (hc == 4 && d <= 2560) {
        hc_norm16_cached<true>({R + t * nd, y + (int64_t)t * d, inj + t * 4, w, xn + t * nd, sc + t * 4, d, eps});
        return;
    }
    __shared__ float red[TPB / WAVE][4], s[4];
    const int lane = threadIdx.x % WAVE, wv = threadIdx.x / WAVE;
    float* r = R + t * nd;
    const float* yt = y + (int64_t)t * d;
    for (int g = 0; g < hc; g++) {
        const float f = 2.0f * sigm(inj[t * 4 + g] / hc);
        float ss = 0;
        for (int i = threadIdx.x; i < d; i += TPB) {
            const float v = r[g * d + i] + yt[i] * f;
            r[g * d + i] = v;
            ss += v * v;
        }
        ss = wave_sum(ss);
        if (lane == 0) red[wv][g] = ss;
    }
    __syncthreads();
    if ((int)threadIdx.x < hc) {
        float tt = 0;
        for (int i = 0; i < TPB / WAVE; i++) tt += red[i][threadIdx.x];
        s[threadIdx.x] = rsqrtf(tt / d + eps);
        sc[t * 4 + threadIdx.x] = s[threadIdx.x];
    }
    __syncthreads();
    for (int64_t j = threadIdx.x; j < nd; j += TPB) xn[t * nd + j] = (_Float16)(r[j] * s[j / d] * w[j]);
}

__global__ void k_act16(Act16Args a) {
    const auto& [x, y, n, scale] = a;
    const int64_t i = (int64_t)blockIdx.x * TPB + threadIdx.x;
    if (i < n) y[i] = (_Float16)silu_f(x[i] * scale);
}

__global__ void k_mix(MixArgs a) {
    const auto& [R, sc, w, gate, mixed, mixed16, n, hc, d] = a;
    const int64_t i = (int64_t)blockIdx.x * TPB + threadIdx.x;
    if (i >= (int64_t)n * d) return;
    const int64_t t = i / d, k = i % d, nd = (int64_t)hc * d;
    float s = 0;
    for (int g = 0; g < hc; g++) {
        const int64_t j = t * nd + g * d + k;
        s += R[j] * sc[t * 4 + g] * w[g * d + k] * sigm(gate[j]);
    }
    const float m = s / hc;
    mixed[i] = m;
    mixed16[i] = (_Float16)m;
}

__global__ void __launch_bounds__(TPB) k_combine(CombineArgs a) {
    const auto& [R, y, inj, n, hc, d] = a;
    const int t = blockIdx.x;
    if (t >= n) return;
    const int64_t nd = (int64_t)hc * d;
    float* r = R + t * nd;
    const float* yt = y + (int64_t)t * d;
    float f[4];
    for (int g = 0; g < hc; g++) f[g] = 2.0f * sigm(inj[t * 4 + g] / hc);
    for (int i = threadIdx.x; i < d; i += TPB) {
        const float yv = yt[i];
        for (int g = 0; g < hc; g++) r[g * d + i] += yv * f[g];
    }
}

__global__ void k_to16(To16Args a) {
    const auto& [x, ldx, y, ldy, rows, cols] = a;
    const int64_t i = (int64_t)blockIdx.x * TPB + threadIdx.x;
    if (i >= (int64_t)rows * cols) return;
    y[i / cols * ldy + i % cols] = (_Float16)x[i / cols * ldx + i % cols];
}

__global__ void k_hc_mean(HcMeanArgs a) {
    const auto& [R, F, n, hc, d, ldf, col0] = a;
    const int64_t i = (int64_t)blockIdx.x * TPB + threadIdx.x;
    if (i >= (int64_t)n * d) return;
    const int64_t t = i / d, k = i % d;
    float s = 0;
    for (int g = 0; g < hc; g++) s += R[t * hc * d + g * d + k];
    F[t * ldf + col0 + k] = s * (1.0f / hc);
}

__global__ void k_ring_store(RingStoreArgs a) {
    const auto& [src, ring, n, pos0, cols, nring] = a;
    const int keep = min(n, nring);
    const int64_t i = (int64_t)blockIdx.x * TPB + threadIdx.x;
    if (i >= (int64_t)keep * cols) return;
    const int64_t t = n - keep + i / cols, c = i % cols;
    ring[((pos0 + t) % nring) * cols + c] = src[t * cols + c];
}

}  // namespace

void launch_bcast(const BcastArgs& a, hipStream_t st) {
    k_bcast<<<blocks_for((int64_t)a.n * a.hc * a.d), TPB, 0, st>>>(a);
}
void launch_norm16(const Norm16Args& a, int n_tokens, hipStream_t st) {
    const int64_t nd = (int64_t)a.hc * a.d;
    for_row_pieces(n_tokens, [&](int t0, int m) {
        Norm16Args b = a;
        b.R += t0 * nd, b.xn += t0 * nd, b.sc += t0 * 4;
        k_norm16<<<m, TPB, 0, st>>>(b);
    });
}
void launch_pack_inj4(const _Float16* src, _Float16* dst, int cols, hipStream_t st) {
    k_pack_inj4<<<blocks_for(cols), TPB, 0, st>>>(src, dst, cols);
}
void launch_norm_fp8_inj(const NormFp8InjArgs& a, int n_tokens, hipStream_t st) {
    const int64_t nd = (int64_t)4 * a.d;
    for_row_pieces(n_tokens, [&](int t0, int m) {
        NormFp8InjArgs b = a;
        b.R += t0 * nd, b.x8 += t0 * nd, b.sx += t0, b.sc += t0 * 4;
        if (b.y) b.y += (int64_t)t0 * a.d;
        if (b.inj_in) b.inj_in += t0 * 4;
        if (b.inj_out) b.inj_out += t0 * 4;
        if (b.y)
            k_norm_fp8_inj<true><<<m, TPB, 0, st>>>(b);
        else
            k_norm_fp8_inj<false><<<m, TPB, 0, st>>>(b);
    });
}
void launch_mtp_in16(const MtpIn16Args& a, int blocks, hipStream_t st) { k_mtp_in16<<<blocks, TPB, 0, st>>>(a); }
void launch_combine_norm16(const CombineNorm16Args& a, int n_tokens, hipStream_t st) {
    const int64_t nd = (int64_t)a.hc * a.d;
    for_row_pieces(n_tokens, [&](int t0, int m) {
        CombineNorm16Args b = a;
        b.R += t0 * nd, b.y += (int64_t)t0 * a.d, b.inj += t0 * 4, b.xn += t0 * nd, b.sc += t0 * 4;
        k_combine_norm16<<<m, TPB, 0, st>>>(b);
    });
}
void launch_act16(const Act16Args& a, hipStream_t st) { k_act16<<<blocks_for(a.n), TPB, 0, st>>>(a); }
void launch_mix(const MixArgs& a, hipStream_t st) { k_mix<<<blocks_for((int64_t)a.n * a.d), TPB, 0, st>>>(a); }
void launch_combine(const CombineArgs& a, hipStream_t st) {
    const int64_t nd = (int64_t)a.hc * a.d;
    for_row_pieces(a.n, [&](int t0, int m) {
        CombineArgs b = a;
        b.R += t0 * nd, b.y += (int64_t)t0 * a.d, b.inj += t0 * 4, b.n = m;
        k_combine<<<m, TPB, 0, st>>>(b);
    });
}
void launch_to16(const To16Args& a, hipStream_t st) { k_to16<<<blocks_for((int64_t)a.rows * a.cols), TPB, 0, st>>>(a); }
void launch_hc_mean(const HcMeanArgs& a, hipStream_t st) {
    k_hc_mean<<<blocks_for((int64_t)a.n * a.d), TPB, 0, st>>>(a);
}
void launch_ring_store(const RingStoreArgs& a, hipStream_t st) {
    k_ring_store<<<blocks_for((int64_t)std::min(a.n, a.nring) * a.cols), TPB, 0, st>>>(a);
}

}  // namespace tona::gpu
