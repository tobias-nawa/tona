// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Decode kernels for mistral3 (Ministral 3 14B Instruct): GQA-shared tiled Wave32 Split-K FlashDecoding on FP16 KV
// caches (eliminating G-fold KV read amplification and per-token barriers), plus fused residual-add/RMSNorm/Q8,
// SwiGLU/Q8, and Split-K-reduce/Q8 kernels for single-token HIP graph decode.
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

#include "backends/hip/models/ministral3/kernels.h"
#include "backends/hip/models/ministral3/kv8_read.h"
#include "base/env.h"

namespace tona::gpu::ministral3 {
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

// F is the row format as a template argument: the unpacking branches and the row offsets fold at compile time, as they
// did when the cache had one format (a runtime format in the inner loop cost the decode pass about 1% at 16K context)
template <int THREADS, tona::kv8::RowFormat F>
__device__ __forceinline__ void stage_kv_tile(const AttnArgs& a, int kvh, int64_t pb, int cnt,
                                              _Float16 (&ks)[kTileK][128], _Float16 (&vs)[kTileK][128]) {
    const int tid = (int)threadIdx.x;
    for (int idx = tid; idx < kTileK * 16; idx += THREADS) {
        const int t = idx >> 4;
        const int d8 = (idx & 15) * 8;
        uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
        if (t < cnt && a.kv8) {
            constexpr tona::kv8::RowFormat f = F;
            const tona::kv8::RowShape shape{a.nkv, a.hd, f};
            const uint8_t* const r = tona::gpu::kv8_row_at(a.kv8, pb + t, shape);
            const Kv8Half8 k8 = tona::gpu::kv8_at8_f16(r, shape, kvh, false, d8),
                           v8 = tona::gpu::kv8_at8_f16(r, shape, kvh, true, d8);
            kv = *reinterpret_cast<const uint4*>(&k8);
            vv = *reinterpret_cast<const uint4*>(&v8);
        } else if (t < cnt) {
            const int64_t off = ((pb + t) * a.nkv + kvh) * 128 + d8;
            kv = *reinterpret_cast<const uint4*>(a.kc + off);
            vv = *reinterpret_cast<const uint4*>(a.vc + off);
        }
        *reinterpret_cast<uint4*>(&ks[t][d8]) = kv;
        *reinterpret_cast<uint4*>(&vs[t][d8]) = vv;
    }
}

struct WaveAcc {
    float mx;
    float sum;
    float4 acc;
};

__device__ __forceinline__ void attend_tile_wave(float4 qv, int lane, int cnt, const _Float16 (&ks)[kTileK][128],
                                                 const _Float16 (&vs)[kTileK][128], WaveAcc& st) {
    float tile_mx = st.mx;
    float dots[kTileK];
#pragma unroll
    for (int t = 0; t < kTileK; ++t) {
        if (t < cnt) {
            const uint2 raw = *reinterpret_cast<const uint2*>(&ks[t][lane * 4]);
            _Float16 kh[4];
            __builtin_memcpy(kh, &raw, 8);
            const float dot =
                wave_sum32(qv.x * (float)kh[0] + qv.y * (float)kh[1] + qv.z * (float)kh[2] + qv.w * (float)kh[3]);
            dots[t] = dot;
            tile_mx = fmaxf(tile_mx, dot);
        } else {
            dots[t] = -INFINITY;
        }
    }
    const float os = st.mx > -INFINITY ? expf(st.mx - tile_mx) : 0.0f;
    st.acc.x *= os;
    st.acc.y *= os;
    st.acc.z *= os;
    st.acc.w *= os;
    st.sum *= os;
    st.mx = tile_mx;
#pragma unroll
    for (int t = 0; t < kTileK; ++t) {
        if (t < cnt) {
            const float wv = expf(dots[t] - st.mx);
            st.sum += wv;
            const uint2 raw = *reinterpret_cast<const uint2*>(&vs[t][lane * 4]);
            _Float16 vh[4];
            __builtin_memcpy(vh, &raw, 8);
            st.acc.x += wv * (float)vh[0];
            st.acc.y += wv * (float)vh[1];
            st.acc.z += wv * (float)vh[2];
            st.acc.w += wv * (float)vh[3];
        }
    }
}

// One workgroup per (kv_head, split) with G waves (one wave per Q head sharing the KV head).
// Tiles 16 KV tokens into 8 KB LDS with coalesced 128-bit loads and pure Wave32 shfl reductions.
template <int G, tona::kv8::RowFormat F>
__global__ void __launch_bounds__(G* kWave) k_m3_attn_decode_gqa_s1(AttnArgs a) {
    constexpr int THREADS = G * kWave;
    __shared__ __attribute__((aligned(16))) _Float16 ks[kTileK][128], vs[kTileK][128];
    const int kvh = (int)blockIdx.x, sp = (int)blockIdx.y;
    const int w = (int)threadIdx.x / kWave, lane = (int)threadIdx.x % kWave;
    const int qh = kvh * G + w;
    const int64_t pos = a.pos_dev ? *a.pos_dev : a.pos0;
    const int64_t seq = pos + 1;
    const int64_t chunk = (seq + a.splits - 1) / a.splits;
    const int64_t p0 = (int64_t)sp * chunk;
    const int64_t p1 = p0 + chunk < seq ? p0 + chunk : seq;

    const float scale = rsqrtf(128.0f);
    float4 qv = *reinterpret_cast<const float4*>(a.q + (int64_t)qh * 128 + lane * 4);
    qv.x *= scale;
    qv.y *= scale;
    qv.z *= scale;
    qv.w *= scale;

    WaveAcc st{-INFINITY, 0.0f, make_float4(0.0f, 0.0f, 0.0f, 0.0f)};
    for (int64_t pb = p0; pb < p1; pb += kTileK) {
        const int cnt = (int)(pb + kTileK < p1 ? kTileK : p1 - pb);
        stage_kv_tile<THREADS, F>(a, kvh, pb, cnt, ks, vs);
        __syncthreads();
        attend_tile_wave(qv, lane, cnt, ks, vs, st);
        __syncthreads();
    }
    const int64_t pidx = (int64_t)qh * a.splits + sp;
    *reinterpret_cast<float4*>(a.part_o + pidx * 128 + lane * 4) = st.acc;
    if (lane == 0) a.part_m[pidx] = st.mx, a.part_s[pidx] = st.sum;
}

// Split-K reduction with optional fused Q8 quantization (128 threads = 4 waves = 4 Q8 blocks of 32 per head).
__global__ void __launch_bounds__(128) k_m3_attn_decode_s2_q8(AttnArgs a) {
    const int qh = (int)blockIdx.x, d = (int)threadIdx.x;
    const int64_t base = (int64_t)qh * a.splits;
    float mx = -INFINITY;
    for (int sp = 0; sp < a.splits; ++sp) mx = fmaxf(mx, a.part_m[base + sp]);
    float sum = 0.0f, acc = 0.0f;
    for (int sp = 0; sp < a.splits; ++sp) {
        const float s = a.part_s[base + sp];
        if (s <= 0.0f) continue;
        const float w = expf(a.part_m[base + sp] - mx);
        acc += w * a.part_o[(base + sp) * 128 + d];
        sum += w * s;
    }
    const float val = sum > 0.0f ? acc / sum : 0.0f;
    const int idx = qh * 128 + d;
    if (a.out) a.out[idx] = val;
    if (a.xq) wave_quantize_q8(val, idx, d & 31, a.xq, a.xqm);
}

// Single-token fused residual add + RMSNorm + Q8 quantization (1 block of 256 threads = 8 waves).
__global__ void __launch_bounds__(256) k_m3_add_rmsnorm_q8(AddRmsNormQ8Args a) {
    __shared__ float smem[8];
    const int tid = (int)threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int d4 = a.d >> 2;
    float4* const xr = reinterpret_cast<float4*>(a.x);
    const float4* const ar = a.add ? reinterpret_cast<const float4*>(a.add) : nullptr;
    float ss = 0.0f;
    for (int i = tid; i < d4; i += 256) {
        float4 v = xr[i];
        if (ar) {
            const float4 dv = ar[i];
            v.x += dv.x;
            v.y += dv.y;
            v.z += dv.z;
            v.w += dv.w;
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

// Single-token fused SwiGLU + Q8 quantization (1 wave per 32-element Q8 block).
__global__ void __launch_bounds__(256) k_m3_swiglu_q8(SwiGluQ8Args a) {
    const int idx = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (idx >= a.ff) return;
    const float gv = a.g[idx];
    const float v = (gv / (1.0f + expf(-gv))) * a.u[idx];
    if (a.y) a.y[idx] = v;
    wave_quantize_q8(v, idx, idx & 31, a.xq, a.xqm);
}

template <int G>
void launch_gqa_split(const AttnArgs& a, hipStream_t st) {
    const dim3 grid(a.nkv, a.splits);
    dispatch_row_format(a.kv8_fmt,
                        [&](auto fc) { k_m3_attn_decode_gqa_s1<G, fc.value><<<grid, G * kWave, 0, st>>>(a); });
    k_m3_attn_decode_s2_q8<<<a.nh, 128, 0, st>>>(a);
}

}  // namespace

bool launch_attn_decode_gqa(const AttnArgs& a, hipStream_t st) {
    static const bool legacy = tona::env::flag("TONA_M3_DECODE_LEGACY");
    if (legacy || a.hd != 128 || a.nkv <= 0 || a.nh % a.nkv != 0) return false;
    switch (a.nh / a.nkv) {
        case 1:
            launch_gqa_split<1>(a, st);
            return true;
        case 2:
            launch_gqa_split<2>(a, st);
            return true;
        case 4:
            launch_gqa_split<4>(a, st);
            return true;
        case 8:
            launch_gqa_split<8>(a, st);
            return true;
        default:
            return false;
    }
}

void launch_add_rmsnorm_q8(const AddRmsNormQ8Args& a, hipStream_t st) { k_m3_add_rmsnorm_q8<<<1, 256, 0, st>>>(a); }

void launch_swiglu_q8(const SwiGluQ8Args& a, hipStream_t st) {
    k_m3_swiglu_q8<<<(unsigned)((a.ff + 255) / 256), 256, 0, st>>>(a);
}

}  // namespace tona::gpu::ministral3
