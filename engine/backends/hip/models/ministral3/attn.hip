// Fast GQA attention kernels for mistral3 (Ministral 3 14B Instruct, head_dim = 128):
// 1. Decode: 1 wave per Q head (32 lanes x 4 dims via float4/ushort4), all GQA Q heads of one KV head co-scheduled in
//    one block so K/V hit L0 cache across the group, zero __syncthreads() in the KV loop, and fused in-register Q8
//    quantization of the output vector.
// 2. Prefill: tiled LDS FlashAttention-2 (BK = 32 KV tokens in 16 KB LDS, 8 query tokens x GQA heads per block -> up to
//    32x K/V reuse, 32x fewer barriers than per-token reduction).
#include <algorithm>
#include <cmath>

#include "backends/hip/kernels/fattn_wave.h"
#include "backends/hip/models/ministral3/kernels.h"

namespace tona::gpu::ministral3 {

namespace {

__device__ __forceinline__ float wave_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

__device__ __forceinline__ float block_sum_128(float v, float* smem) {
    const int tid = threadIdx.x;
    v = wave_sum(v);
    if ((tid & 31) == 0) smem[tid >> 5] = v;
    __syncthreads();
    if (tid == 0) smem[0] = smem[0] + smem[1] + smem[2] + smem[3];
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float4 load_h4(const _Float16* p) {
    const ushort4 raw = *reinterpret_cast<const ushort4*>(p);
    const _Float16* h = reinterpret_cast<const _Float16*>(&raw);
    return {(float)h[0], (float)h[1], (float)h[2], (float)h[3]};
}

// Quantize 128 dims held as 4 floats per lane (32 lanes = 4 Q8 blocks of 32, 8 lanes per block) directly in registers.
__device__ __forceinline__ void wave_store_q8_4(float4 v, int qh, int lane, int8_t* xq, Q8Meta* xm) {
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    const float d = amax / 127.0f;
    const float inv = d > 0.0f ? 1.0f / d : 0.0f;
    const int q0 = d > 0.0f ? (int)rintf(v.x * inv) : 0;
    const int q1 = d > 0.0f ? (int)rintf(v.y * inv) : 0;
    const int q2 = d > 0.0f ? (int)rintf(v.z * inv) : 0;
    const int q3 = d > 0.0f ? (int)rintf(v.w * inv) : 0;
    const int64_t base = (int64_t)qh * 128 + lane * 4;
    xq[base] = (int8_t)q0;
    xq[base + 1] = (int8_t)q1;
    xq[base + 2] = (int8_t)q2;
    xq[base + 3] = (int8_t)q3;
    int s = q0 + q1 + q2 + q3;
    s += __shfl_xor(s, 2, 32);
    s += __shfl_xor(s, 1, 32);
    const int blk = qh * 4 + (lane >> 3);
    if ((lane & 7) == 0) xm[blk].d = d, xm[blk].s0 = (int16_t)s;
    if ((lane & 7) == 4) xm[blk].s1 = (int16_t)s;
}

__device__ __forceinline__ void attn_step(float4 qv, float4 kv, float4 vv, float& mx, float& sum, float4& acc) {
    const float dot = wave_sum(fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w))));
    const float nm = fmaxf(mx, dot);
    const float os = __expf(mx - nm), cs = __expf(dot - nm);
    acc.x = fmaf(acc.x, os, cs * vv.x);
    acc.y = fmaf(acc.y, os, cs * vv.y);
    acc.z = fmaf(acc.z, os, cs * vv.z);
    acc.w = fmaf(acc.w, os, cs * vv.w);
    sum = fmaf(sum, os, cs);
    mx = nm;
}

// Fast hd=128 GQA FlashDecoding stage 1: block = (kvh, split), 1 wave per Q head in the GQA group, 4x KV prefetch.
__global__ void k_m3_attn_decode_hd128_s1(AttnArgs a) {
    const int kvh = blockIdx.x, sp = blockIdx.y;
    const int gqa = a.nh / a.nkv;
    const int wv = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (wv >= gqa) return;
    const int qh = kvh * gqa + wv;
    const float scale = rsqrtf(128.0f);
    const float4 qraw = reinterpret_cast<const float4*>(a.q + (int64_t)qh * 128)[lane];
    const float4 qv{qraw.x * scale, qraw.y * scale, qraw.z * scale, qraw.w * scale};
    const int64_t seq = (a.pos_dev ? *a.pos_dev : a.pos0) + 1;
    const int64_t chunk = (seq + a.splits - 1) / a.splits;
    const int64_t p0 = (int64_t)sp * chunk;
    const int64_t p1 = (p0 + chunk < seq) ? (p0 + chunk) : seq;
    float mx = -INFINITY, sum = 0.0f;
    float4 acc{0.0f, 0.0f, 0.0f, 0.0f};
    const int64_t kv_stride = (int64_t)a.nkv * 128;
    const _Float16* kp = a.kc + (p0 * a.nkv + kvh) * 128 + lane * 4;
    const _Float16* vp = a.vc + (p0 * a.nkv + kvh) * 128 + lane * 4;
    int64_t p = p0;
    for (; p + 3 < p1; p += 4, kp += 4 * kv_stride, vp += 4 * kv_stride) {
        const float4 k0 = load_h4(kp);
        const float4 k1 = load_h4(kp + kv_stride);
        const float4 k2 = load_h4(kp + 2 * kv_stride);
        const float4 k3 = load_h4(kp + 3 * kv_stride);
        const float4 v0 = load_h4(vp);
        const float4 v1 = load_h4(vp + kv_stride);
        const float4 v2 = load_h4(vp + 2 * kv_stride);
        const float4 v3 = load_h4(vp + 3 * kv_stride);
        attn_step(qv, k0, v0, mx, sum, acc);
        attn_step(qv, k1, v1, mx, sum, acc);
        attn_step(qv, k2, v2, mx, sum, acc);
        attn_step(qv, k3, v3, mx, sum, acc);
    }
    for (; p < p1; ++p, kp += kv_stride, vp += kv_stride) attn_step(qv, load_h4(kp), load_h4(vp), mx, sum, acc);
    if (a.splits == 1) {
        const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
        const float4 outv{acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv};
        if (a.out) reinterpret_cast<float4*>(a.out + (int64_t)qh * 128)[lane] = outv;
        if (a.out_q8) wave_store_q8_4(outv, qh, lane, a.out_q8, a.out_meta);
        return;
    }
    const int64_t pidx = (int64_t)qh * a.splits + sp;
    reinterpret_cast<float4*>(a.part_o + pidx * 128)[lane] = acc;
    if (lane == 0) a.part_m[pidx] = mx, a.part_s[pidx] = sum;
}

// Fast hd=128 stage 2 merge + fused Q8 quantization: 1 wave per Q head, 4 dims per lane.
__global__ void k_m3_attn_decode_hd128_s2(AttnArgs a) {
    const int qh = blockIdx.x, lane = threadIdx.x & 31;
    const int64_t base = (int64_t)qh * a.splits;
    float mx = -INFINITY;
    for (int sp = 0; sp < a.splits; ++sp) mx = fmaxf(mx, a.part_m[base + sp]);
    float sum = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int sp = 0; sp < a.splits; ++sp) {
        const float s = a.part_s[base + sp];
        if (s <= 0.0f) continue;
        const float w = expf(a.part_m[base + sp] - mx);
        const float4 po = reinterpret_cast<const float4*>(a.part_o + (base + sp) * 128)[lane];
        a0 = fmaf(w, po.x, a0);
        a1 = fmaf(w, po.y, a1);
        a2 = fmaf(w, po.z, a2);
        a3 = fmaf(w, po.w, a3);
        sum = fmaf(w, s, sum);
    }
    const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
    const float4 outv{a0 * inv, a1 * inv, a2 * inv, a3 * inv};
    if (a.out) reinterpret_cast<float4*>(a.out + (int64_t)qh * 128)[lane] = outv;
    if (a.out_q8) wave_store_q8_4(outv, qh, lane, a.out_q8, a.out_meta);
}

// Stage FP16 K and transposed V^T for cells [c0, c0 + cn) directly into LDS using the layout of fattn_wave.h.
template <int HD, int CCB, int THREADS>
__device__ __forceinline__ void m3_stage_fp16(const AttnArgs& a, int kvh, _Float16* Ks, _Float16* Vt, int64_t c0,
                                              int cn) {
    using G = tona::gpu::fw::Geo<HD, CCB>;
    constexpr int GROUPS = HD / 8, ITEMS = CCB * GROUPS;
    static_assert(ITEMS % THREADS == 0, "uniform staging");
#pragma unroll
    for (int i = 0; i < ITEMS / THREADS; ++i) {
        const int it = threadIdx.x + i * THREADS;
        const int cc = it % CCB, gq = it / CCB;
        tona::gpu::fa::half8 kh8 = {}, vh8 = {};
        if (cc < cn) {
            const int64_t off = ((c0 + cc) * a.nkv + kvh) * HD + gq * 8;
            kh8 = *reinterpret_cast<const tona::gpu::fa::half8*>(a.kc + off);
            vh8 = *reinterpret_cast<const tona::gpu::fa::half8*>(a.vc + off);
        }
        *reinterpret_cast<tona::gpu::fa::half8*>(&Ks[cc * G::LQ + gq * 8]) = kh8;
#pragma unroll
        for (int j = 0; j < 8; ++j) Vt[(gq * 8 + j) * G::VS + cc] = vh8[j];
    }
}

// WMMA FlashAttention-2 prefill (fattn_wave.h) over FP16 KV caches: 16 waves per block, CCB = 64 cells staged in LDS,
// heaviest causal tiles scheduled first.
template <int HD, int G, int W, int CCB>
__global__ void __launch_bounds__(W * 32) k_m3_attn_prefill_wmma(AttnArgs a) {
    constexpr int TT = 16 / G, THREADS = W * 32;
    using Geo = tona::gpu::fw::Geo<HD, CCB>;
    __shared__ __attribute__((aligned(16))) _Float16 sm[Geo::BYTES / 2];
    _Float16* const Ks = sm;
    _Float16* const Vt = sm + CCB * Geo::LQ;
    const int ntile = (a.nt + TT * W - 1) / (TT * W);
    const int tile = ntile - 1 - blockIdx.x / a.nkv, kvh = blockIdx.x % a.nkv, tb = tile * TT * W;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, r16 = lane & 15, kh = (lane >> 4) * 8;
    const int t0 = tb + w * TT, tok = t0 + r16 / G;
    const bool row_ok = tok < a.nt;
    tona::gpu::fw::State<HD> s;
    const float* qr = row_ok ? a.q + ((int64_t)tok * a.nh + kvh * G + r16 % G) * HD : nullptr;
    tona::gpu::fw::load_q<HD>(s, qr, rsqrtf((float)HD), lane);
    const int64_t n_keys = a.pos0 + std::min(tb + TT * W, a.nt);
    const int64_t wave_last = t0 < a.nt ? a.pos0 + std::min(t0 + TT, a.nt) - 1 : -1;
    const int64_t row_pos = a.pos0 + tok;
    for (int64_t c0 = 0; c0 < n_keys; c0 += CCB) {
        const int cn = (int)std::min<int64_t>(CCB, n_keys - c0);
        __syncthreads();
        m3_stage_fp16<HD, CCB, THREADS>(a, kvh, Ks, Vt, c0, cn);
        __syncthreads();
#pragma unroll
        for (int sub = 0; sub < CCB / 16; ++sub) {
            const int64_t cb = c0 + sub * 16;
            if (cb >= c0 + cn || cb > wave_last) continue;
            const int valid = row_ok ? (int)std::min<int64_t>(std::max<int64_t>(row_pos - cb + 1, 0), 16) : 0;
            float m = s.m, l = s.l, al;
            const tona::gpu::fa::half8 pb =
                tona::gpu::fw::softmax(tona::gpu::fw::scores<HD, CCB>(s, Ks, sub, lane), valid, m, l, al, lane);
            s.m = m, s.l = l;
            tona::gpu::fw::accumulate<HD, CCB>(s, Vt, sub, pb, al, lane);
        }
    }
    if (!row_ok) return;
    const int64_t base = ((int64_t)tok * a.nh + kvh * G + r16 % G) * HD;
    const float inv = s.l > 0.0f ? 1.0f / s.l : 0.0f;
#pragma unroll
    for (int d = 0; d < HD / 16; ++d) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int64_t i = base + 16 * d + tona::gpu::wmma_row(kh, e);
            const float ov = s.acc[d][e] * inv;
            if (a.out) a.out[i] = ov;
            if (a.out16) a.out16[i] = (_Float16)ov;
        }
    }
}

template <int G>
void launch_prefill_wmma_128(const AttnArgs& a, hipStream_t st) {
    constexpr int TT = 16 / G, W = 16, CCB = 64;
    const int blocks = (a.nt + TT * W - 1) / (TT * W) * a.nkv;
    k_m3_attn_prefill_wmma<128, G, W, CCB><<<blocks, W * 32, 0, st>>>(a);
}

// Generic fallback for non-128 head_dim or GQA > 4 (unit tests with tiny synthetic dims).
__global__ void k_m3_attn_decode_gen_s1(AttnArgs a) {
    __shared__ float qs[128], red[4];
    const int qh = blockIdx.x, sp = blockIdx.y, d = threadIdx.x;
    const int kvh = qh / (a.nh / a.nkv);
    qs[d] = (d < a.hd) ? a.q[(int64_t)qh * a.hd + d] * rsqrtf((float)a.hd) : 0.0f;
    __syncthreads();
    const int64_t seq = (a.pos_dev ? *a.pos_dev : a.pos0) + 1;
    const int64_t chunk = (seq + a.splits - 1) / a.splits;
    const int64_t p0 = (int64_t)sp * chunk, p1 = (p0 + chunk < seq) ? (p0 + chunk) : seq;
    float mx = -INFINITY, sum = 0.0f, acc = 0.0f;
    for (int64_t p = p0; p < p1; ++p) {
        const int64_t off = (p * a.nkv + kvh) * a.hd + d;
        const float dot = block_sum_128(qs[d] * ((d < a.hd) ? (float)a.kc[off] : 0.0f), red);
        const float nm = fmaxf(mx, dot), os = expf(mx - nm), cs = expf(dot - nm);
        acc = acc * os + cs * ((d < a.hd) ? (float)a.vc[off] : 0.0f);
        sum = sum * os + cs, mx = nm;
    }
    if (a.splits == 1) {
        if (d < a.hd) a.out[(int64_t)qh * a.hd + d] = sum > 0.0f ? acc / sum : 0.0f;
        return;
    }
    const int64_t pidx = (int64_t)qh * a.splits + sp;
    if (d < a.hd) a.part_o[pidx * a.hd + d] = acc;
    if (d == 0) a.part_m[pidx] = mx, a.part_s[pidx] = sum;
}

__global__ void k_m3_attn_decode_gen_s2(AttnArgs a) {
    const int qh = blockIdx.x, d = threadIdx.x;
    if (d >= a.hd) return;
    const int64_t base = (int64_t)qh * a.splits;
    float mx = -INFINITY, sum = 0.0f, acc = 0.0f;
    for (int sp = 0; sp < a.splits; ++sp) mx = fmaxf(mx, a.part_m[base + sp]);
    for (int sp = 0; sp < a.splits; ++sp) {
        const float s = a.part_s[base + sp];
        if (s <= 0.0f) continue;
        const float w = expf(a.part_m[base + sp] - mx);
        acc += w * a.part_o[(base + sp) * a.hd + d], sum += w * s;
    }
    a.out[(int64_t)qh * a.hd + d] = sum > 0.0f ? acc / sum : 0.0f;
}

__global__ void k_m3_attn_prefill_gen(AttnArgs a) {
    __shared__ float qs[128], red[4];
    const int qh = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const int kvh = qh / (a.nh / a.nkv);
    const int64_t qoff = ((int64_t)t * a.nh + qh) * a.hd + d;
    qs[d] = (d < a.hd) ? a.q[qoff] * rsqrtf((float)a.hd) : 0.0f;
    __syncthreads();
    const int64_t seq = a.pos0 + t + 1;
    float mx = -INFINITY, sum = 0.0f, acc = 0.0f;
    for (int64_t p = 0; p < seq; ++p) {
        const int64_t off = (p * a.nkv + kvh) * a.hd + d;
        const float dot = block_sum_128(qs[d] * ((d < a.hd) ? (float)a.kc[off] : 0.0f), red);
        const float nm = fmaxf(mx, dot), os = expf(mx - nm), cs = expf(dot - nm);
        acc = acc * os + cs * ((d < a.hd) ? (float)a.vc[off] : 0.0f);
        sum = sum * os + cs, mx = nm;
    }
    if (d < a.hd) {
        const float val = sum > 0.0f ? acc / sum : 0.0f;
        a.out[qoff] = val;
        if (a.out16) a.out16[qoff] = (_Float16)val;
    }
}

}  // namespace

void launch_attn_decode(const AttnArgs& a, hipStream_t st) {
    const int gqa = a.nh / a.nkv;
    if (a.hd == 128 && a.nh % a.nkv == 0 && gqa <= 8) {
        k_m3_attn_decode_hd128_s1<<<dim3(a.nkv, a.splits), gqa * 32, 0, st>>>(a);
        if (a.splits > 1) k_m3_attn_decode_hd128_s2<<<a.nh, 32, 0, st>>>(a);
        return;
    }
    k_m3_attn_decode_gen_s1<<<dim3(a.nh, a.splits), 128, 0, st>>>(a);
    if (a.splits > 1) k_m3_attn_decode_gen_s2<<<a.nh, 128, 0, st>>>(a);
    if (a.out_q8) quantize_q8(a.out, (int64_t)a.nh * a.hd, {a.out_q8, a.out_meta}, st);
}

void launch_attn_prefill(const AttnArgs& a, hipStream_t st) {
    if (a.hd == 128 && a.nkv > 0 && a.nh % a.nkv == 0) {
        switch (a.nh / a.nkv) {
            case 1:
                launch_prefill_wmma_128<1>(a, st);
                return;
            case 2:
                launch_prefill_wmma_128<2>(a, st);
                return;
            case 4:
                launch_prefill_wmma_128<4>(a, st);
                return;
            case 8:
                launch_prefill_wmma_128<8>(a, st);
                return;
            default:
                break;
        }
    }
    k_m3_attn_prefill_gen<<<dim3(a.nh, a.nt), 128, 0, st>>>(a);
}

}  // namespace tona::gpu::ministral3
