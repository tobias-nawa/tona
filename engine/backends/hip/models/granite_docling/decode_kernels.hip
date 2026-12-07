// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Decode kernels for Granite Docling V2 (500M hd=64 and 2B hd=128): GQA-shared tiled Wave32 Split-K FlashDecoding
// with Granite muP attention_multiplier, plus fused scaled-residual-add/RMSNorm/Q8 and SwiGLU/Q8 for HIP graph decode.
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

#include "backends/hip/models/granite_docling/kernels.h"
#include "base/env.h"

namespace tona::gpu::granite_docling {
namespace {

constexpr int kWave = 32;
constexpr int kTileK = 16;

__device__ __forceinline__ float wave_sum32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, kWave);
    return v;
}

__device__ __forceinline__ void wave_quantize_q8(float v, int idx, int lane, int8_t* xq, Q8Meta* xqm) {
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, kWave));
    const float d = amax / 127.0f;
    const int qi = d > 0.0f ? (int)rintf(v / d) : 0;
    int s = qi;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) s += __shfl_xor(s, off, kWave);
    xq[idx] = (int8_t)qi;
    if (lane == 0) xqm[idx >> 5].d = d, xqm[idx >> 5].s0 = (int16_t)s;
    if (lane == 16) xqm[idx >> 5].s1 = (int16_t)s;
}

template <int HD, int THREADS>
__device__ __forceinline__ void stage_kv_tile(const AttnArgs& a, int kvh, int64_t pb, int cnt,
                                              _Float16 (&ks)[kTileK][HD], _Float16 (&vs)[kTileK][HD]) {
    constexpr int kGroups = HD / 8;
    const int tid = (int)threadIdx.x;
    for (int idx = tid; idx < kTileK * kGroups; idx += THREADS) {
        const int t = idx / kGroups;
        const int d8 = (idx % kGroups) * 8;
        uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
        if (t < cnt) {
            const int64_t off = ((pb + t) * a.nkv + kvh) * HD + d8;
            kv = *reinterpret_cast<const uint4*>(a.kc + off);
            vv = *reinterpret_cast<const uint4*>(a.vc + off);
        }
        *reinterpret_cast<uint4*>(&ks[t][d8]) = kv;
        *reinterpret_cast<uint4*>(&vs[t][d8]) = vv;
    }
}

template <int E>
struct WaveAcc {
    float mx;
    float sum;
    float acc[E];
};

template <int HD>
__device__ __forceinline__ void attend_tile_wave(const float (&qv)[HD / kWave], int lane, int cnt,
                                                 const _Float16 (&ks)[kTileK][HD], const _Float16 (&vs)[kTileK][HD],
                                                 WaveAcc<HD / kWave>& st) {
    constexpr int E = HD / kWave;  // 2 for hd=64, 4 for hd=128
    float tile_mx = st.mx;
    float dots[kTileK];
#pragma unroll
    for (int t = 0; t < kTileK; ++t) {
        if (t < cnt) {
            float partial = 0.0f;
#pragma unroll
            for (int e = 0; e < E; ++e) partial += qv[e] * (float)ks[t][lane * E + e];
            const float dot = wave_sum32(partial);
            dots[t] = dot;
            tile_mx = fmaxf(tile_mx, dot);
        } else {
            dots[t] = -INFINITY;
        }
    }
    const float os = st.mx > -INFINITY ? expf(st.mx - tile_mx) : 0.0f;
#pragma unroll
    for (int e = 0; e < E; ++e) st.acc[e] *= os;
    st.sum *= os;
    st.mx = tile_mx;
#pragma unroll
    for (int t = 0; t < kTileK; ++t) {
        if (t < cnt) {
            const float wv = expf(dots[t] - st.mx);
            st.sum += wv;
#pragma unroll
            for (int e = 0; e < E; ++e) st.acc[e] += wv * (float)vs[t][lane * E + e];
        }
    }
}

template <int HD, int G>
__global__ void __launch_bounds__(G* kWave) k_gd_attn_decode_gqa_s1(AttnArgs a) {
    constexpr int THREADS = G * kWave;
    constexpr int E = HD / kWave;
    __shared__ __attribute__((aligned(16))) _Float16 ks[kTileK][HD], vs[kTileK][HD];
    const int kvh = (int)blockIdx.x, sp = (int)blockIdx.y;
    const int w = (int)threadIdx.x / kWave, lane = (int)threadIdx.x % kWave;
    const int qh = kvh * G + w;
    const int64_t pos = a.pos_dev ? *a.pos_dev : a.pos0;
    const int64_t seq = pos + 1;
    const int64_t chunk = (seq + a.splits - 1) / a.splits;
    const int64_t p0 = (int64_t)sp * chunk;
    const int64_t p1 = p0 + chunk < seq ? p0 + chunk : seq;

    float qv[E];
#pragma unroll
    for (int e = 0; e < E; ++e) qv[e] = a.q[(int64_t)qh * HD + lane * E + e] * a.attn_scale;

    WaveAcc<E> st{-INFINITY, 0.0f, {}};
    for (int64_t pb = p0; pb < p1; pb += kTileK) {
        const int cnt = (int)(pb + kTileK < p1 ? kTileK : p1 - pb);
        stage_kv_tile<HD, THREADS>(a, kvh, pb, cnt, ks, vs);
        __syncthreads();
        attend_tile_wave<HD>(qv, lane, cnt, ks, vs, st);
        __syncthreads();
    }
    const int64_t pidx = (int64_t)qh * a.splits + sp;
#pragma unroll
    for (int e = 0; e < E; ++e) a.part_o[pidx * HD + lane * E + e] = st.acc[e];
    if (lane == 0) a.part_m[pidx] = st.mx, a.part_s[pidx] = st.sum;
}

template <int HD>
__global__ void __launch_bounds__(HD) k_gd_attn_decode_s2_q8(AttnArgs a) {
    const int qh = (int)blockIdx.x, d = (int)threadIdx.x;
    const int64_t base = (int64_t)qh * a.splits;
    float mx = -INFINITY;
    for (int sp = 0; sp < a.splits; ++sp) mx = fmaxf(mx, a.part_m[base + sp]);
    float sum = 0.0f, acc = 0.0f;
    for (int sp = 0; sp < a.splits; ++sp) {
        const float s = a.part_s[base + sp];
        if (s <= 0.0f) continue;
        const float w = expf(a.part_m[base + sp] - mx);
        acc += w * a.part_o[(base + sp) * HD + d];
        sum += w * s;
    }
    const float val = sum > 0.0f ? acc / sum : 0.0f;
    const int idx = qh * HD + d;
    if (a.out) a.out[idx] = val;
    if (a.xq) wave_quantize_q8(val, idx, d & 31, a.xq, a.xqm);
}

// Single-token fused scaled residual add (x += add * residual_scale) + RMSNorm + Q8 quantization.
__global__ void __launch_bounds__(256) k_gd_add_rmsnorm_q8(AddRmsNormQ8Args a) {
    __shared__ float smem[8];
    const int tid = (int)threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int d4 = a.d >> 2;
    float4* const xr = reinterpret_cast<float4*>(a.x);
    const float4* const ar = a.add ? reinterpret_cast<const float4*>(a.add) : nullptr;
    const float rs = a.residual_scale;
    float ss = 0.0f;
    for (int i = tid; i < d4; i += 256) {
        float4 v = xr[i];
        if (ar) {
            const float4 dv = ar[i];
            v.x += dv.x * rs;
            v.y += dv.y * rs;
            v.z += dv.z * rs;
            v.w += dv.w * rs;
            xr[i] = v;
        }
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    ss = wave_sum32(ss);
    if (lane == 0) smem[wave] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += smem[w];
        smem[0] = rsqrtf(tot / (float)a.d + a.eps);
    }
    __syncthreads();
    const float inv = smem[0];
    const int nblk = a.d >> 5;
    for (int b = wave; b < nblk; b += 8) {
        const int idx = (b << 5) + lane;
        const float v = a.x[idx] * inv * a.w[idx];
        if (a.y) a.y[idx] = v;
        wave_quantize_q8(v, idx, lane, a.xq, a.xqm);
    }
}

__global__ void __launch_bounds__(256) k_gd_swiglu_q8(SwiGluQ8Args a) {
    const int idx = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (idx >= a.ff) return;
    const float gv = a.g[idx];
    const float v = (gv / (1.0f + expf(-gv))) * a.u[idx];
    if (a.y) a.y[idx] = v;
    wave_quantize_q8(v, idx, idx & 31, a.xq, a.xqm);
}

template <int HD, int G>
void launch_gqa_split(const AttnArgs& a, hipStream_t st) {
    k_gd_attn_decode_gqa_s1<HD, G><<<dim3(a.nkv, a.splits), G * kWave, 0, st>>>(a);
    k_gd_attn_decode_s2_q8<HD><<<a.nh, HD, 0, st>>>(a);
}

template <int HD>
bool dispatch_gqa_hd(const AttnArgs& a, hipStream_t st) {
    switch (a.nh / a.nkv) {
        case 1:
            launch_gqa_split<HD, 1>(a, st);
            return true;
        case 2:
            launch_gqa_split<HD, 2>(a, st);
            return true;
        case 4:
            launch_gqa_split<HD, 4>(a, st);
            return true;
        case 8:
            launch_gqa_split<HD, 8>(a, st);
            return true;
        default:
            return false;
    }
}

}  // namespace

bool launch_attn_decode_gqa(const AttnArgs& a, hipStream_t st) {
    static const bool legacy = tona::env::flag("TONA_GD_DECODE_LEGACY");
    if (legacy || a.nkv <= 0 || a.nh % a.nkv != 0) return false;
    if (a.hd == 64) return dispatch_gqa_hd<64>(a, st);
    if (a.hd == 128) return dispatch_gqa_hd<128>(a, st);
    return false;
}

void launch_add_rmsnorm_q8(const AddRmsNormQ8Args& a, hipStream_t st) { k_gd_add_rmsnorm_q8<<<1, 256, 0, st>>>(a); }

void launch_swiglu_q8(const SwiGluQ8Args& a, hipStream_t st) {
    k_gd_swiglu_q8<<<(unsigned)((a.ff + 255) / 256), 256, 0, st>>>(a);
}

}  // namespace tona::gpu::granite_docling
