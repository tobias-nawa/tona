// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "backends/hip/kernels/wmma_f16.h"
// Extended drafter ops for drafter-only profiles (attention sinks, NVFP4 per-tensor scales, anchor ring persistence).
// Kept separate from mega_op_draft.h / mega_op_dattn.h so Qwen4Exp kernels keep byte-identical ISA.
// Part of the drafter kernel translation unit (arch/<name>/draft_kernel.hip, no -fgpu-rdc).
#pragma once

#include "backends/hip/kernels/ops/mega_op_dattn.h"

namespace tona::gpu {
namespace {

// Dynamic conv with per-tensor NVFP4 input scale f[0] (1.0f when unscaled)
__device__ __noinline__ void op_dconv_ext(const MegaOp& op, const Ctx& c) {
    const float* in = (const float*)op.p[0];
    const float* dyn = (const float*)op.p[1];
    const float* base = (const float*)op.p[2];
    float* out = (float*)op.p[3];
    int8_t* q = (int8_t*)op.p[4];
    Q8Meta* meta = (Q8Meta*)op.p[5];
    const int d = op.i[0], grp = op.i[1], side = op.i[2], G = d / grp, P = 4 * G;
    const float in_sc = op.f[0];
    for (int64_t t = c.gt; t < (int64_t)c.nb * d; t += c.GT) {
        const int b = (int)(t / d), ch = (int)(t % d), g = ch / grp;
        float acc = 0;
        for (int tap = 0; tap < 2 && tap <= b; tap++) {
            const float x = in[(int64_t)(b - tap) * d + ch] * in_sc;
            acc += (dyn[(int64_t)b * P + g + G * (tap + 2 * side)] + base[ch + d * (tap + 2 * side)]) * x;
        }
        const float o = op.i[3] ? out[t] + acc : acc;
        out[t] = o;
        if (q) wave_q8(o, t, q, meta);
    }
}

struct DqkRopeExt {
    int64_t pos;
    float base, eps, in_scale;
};

template <typename T>
__device__ __forceinline__ void wave_norm_rope128_ext(const float* src, T* dst, const float* w, const DqkRopeExt& r) {
    const int lane = threadIdx.x % WAVE;
    float v[4], ss = 0;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        v[k] = src[lane + 32 * k] * r.in_scale;
        ss += v[k] * v[k];
    }
    const float scale = rsqrtf(wave_sum(ss) / 128 + r.eps);
#pragma unroll
    for (int k = 0; k < 4; k++) v[k] *= scale * w[lane + 32 * k];
    rope_pair(v[0], v[2], lane, 128, r.pos, r.base);
    rope_pair(v[1], v[3], lane + 32, 128, r.pos, r.base);
#pragma unroll
    for (int k = 0; k < 4; k++) dst[lane + 32 * k] = (T)v[k];
}

// QK norm + RoPE + KV ring write with optional p[7] = float[3]{q_scale, k_scale, v_scale}
template <typename T>
__device__ void op_dqk_ext_t(const MegaOp& op, const Ctx& c) {
    float* q = (float*)op.p[0];
    const float* q_norm = (const float*)op.p[1];
    const float* k = (const float*)op.p[2];
    const float* v = (const float*)op.p[3];
    const float* k_norm = (const float*)op.p[4];
    T* Kc = (T*)op.p[5];
    T* Vc = (T*)op.p[6];
    const float* sc = (const float*)op.p[7];
    const float q_sc = sc ? sc[0] : 1.0f, k_sc = sc ? sc[1] : 1.0f, v_sc = sc ? sc[2] : 1.0f;
    const int nkv = op.i[1], ctx = op.i[2], nh = ctx ? 0 : op.i[0], hd = 128;
    const int64_t ring = op.i[3];
    const int64_t p0 = ctx ? c.pos - c.P->commit : c.pos;
    const int per = nh + nkv;
    for (int64_t u0 = c.gw; u0 < (int64_t)c.nb * per; u0 += c.GW) {
        const int b = (int)(u0 / per), u = (int)(u0 % per);
        const int64_t pos = p0 + b;
        if (u < nh) {
            float* qh = q + ((int64_t)b * op.i[0] + u) * hd;
            wave_norm_rope128_ext<float>(qh, qh, q_norm, {pos, op.f[1], op.f[0], q_sc});
        } else {
            const int h = u - nh;
            const int64_t slot = pos % ring;
            wave_norm_rope128_ext<T>(k + ((int64_t)b * nkv + h) * hd, Kc + (slot * nkv + h) * hd, k_norm,
                                     {pos, op.f[1], op.f[0], k_sc});
            for (int i = c.lane; i < hd; i += WAVE)
                Vc[(slot * nkv + h) * hd + i] = (T)(v[((int64_t)b * nkv + h) * hd + i] * v_sc);
        }
    }
}

__device__ __noinline__ void op_dqk_ext(const MegaOp& op, const Ctx& c) {
    if (op.i[4])
        op_dqk_ext_t<_Float16>(op, c);
    else
        op_dqk_ext_t<float>(op, c);
}

// Softmax over sc[0..n_cells) in LDS with optional per-head attention sink folded with zero V
__device__ __forceinline__ float dattn_ext_softmax(float* sc, int n_cells, float* red, const float* sinks, int h) {
    float mx = -INFINITY;
    for (int ci = threadIdx.x; ci < n_cells; ci += THREADS) mx = fmaxf(mx, sc[ci]);
    mx = block_max(mx, red);
    if (sinks) mx = fmaxf(mx, sinks[h]);
    float sum = 0;
    for (int ci = threadIdx.x; ci < n_cells; ci += THREADS) {
        const float e = __expf(sc[ci] - mx);
        sc[ci] = e;
        sum += e;
    }
    sum = block_sum(sum, red);
    if (sinks) sum += __expf(sinks[h] - mx);
    return sum;
}

__device__ __noinline__ void op_dattn_ext(const MegaOp& op, const Ctx& c) {
    const float* q = (const float*)op.p[0];
    const float* K = (const float*)op.p[1];
    const float* V = (const float*)op.p[2];
    float* o = (float*)op.p[3];
    int8_t* q8 = (int8_t*)op.p[4];
    Q8Meta* meta = (Q8Meta*)op.p[5];
    const float* sinks = (const float*)op.p[7];
    const int nh = op.i[0], nkv = op.i[1], hd = 128, swa = op.i[3];
    const int64_t ring = op.i[4];
    float* red = c.sm;
    float* qh = c.sm + 64;
    float* sc = qh + 256;
    float* part = sc + MAX_CELLS - 512;
    const int wv = threadIdx.x / WAVE;
    for (int hb = blockIdx.x; hb < nh * c.nb; hb += gridDim.x) {
        const int b = hb / nh, h = hb % nh;
        const int64_t p = c.pos + b, c0 = swa > 0 ? std::max<int64_t>(0, p - swa + 1) : 0;
        const int n_cells = (int)(c.pos + c.nb - c0), kvh = h / (nh / nkv);
        lds_sync();
        for (int i = threadIdx.x; i < hd; i += THREADS) qh[i] = q[((int64_t)b * nh + h) * hd + i];
        lds_sync();
        for (int ci = wv; ci < n_cells; ci += MWAVES) {
            const float* kc = K + (((c0 + ci) % ring) * nkv + kvh) * hd;
            float dot = 0;
            for (int i = c.lane; i < hd; i += WAVE) dot += qh[i] * kc[i];
            dot = wave_sum(dot);
            if (c.lane == 0) sc[ci] = dot * op.f[0];
        }
        lds_sync();
        const float sum = dattn_ext_softmax(sc, n_cells, red, sinks, h);
        lds_sync();
        const int i = threadIdx.x % hd, grp = threadIdx.x / hd;
        float acc = 0;
        for (int ci = grp; ci < n_cells; ci += THREADS / hd)
            acc += sc[ci] * V[(((c0 + ci) % ring) * nkv + kvh) * hd + i];
        part[grp * hd + i] = acc;
        lds_sync();
        if (threadIdx.x < hd) {
            float s = 0;
            for (int g = 0; g < THREADS / hd; g++) s += part[g * hd + i];
            const float ov = s / sum;
            o[((int64_t)b * nh + h) * hd + i] = ov;
            wave_q8(ov, ((int64_t)b * nh + h) * hd + i, q8, meta);
        }
    }
}

__device__ __forceinline__ float dattn_ext_merge_weights(const float* src, int ns, const float* sinks, int h,
                                                         float (&w)[ATT_SPL]) {
    constexpr int hd = 128;
    float M = -INFINITY;
    for (int s = 0; s < ns; s++) M = fmaxf(M, src[s * (hd + 2) + hd]);
    if (sinks) M = fmaxf(M, sinks[h]);
    float L = sinks ? __expf(sinks[h] - M) : 0.0f;
#pragma unroll
    for (int s = 0; s < ATT_SPL; s++) {
        w[s] = s < ns ? __expf(src[s * (hd + 2) + hd] - M) : 0.0f;
        L += s < ns ? w[s] * src[s * (hd + 2) + hd + 1] : 0.0f;
    }
    return L;
}

__device__ __noinline__ void op_dattn_merge_ext(const MegaOp& op, const Ctx& c) {
    const float* part = (const float*)op.p[6];
    float* o = (float*)op.p[3];
    int8_t* q8 = (int8_t*)op.p[4];
    Q8Meta* meta = (Q8Meta*)op.p[5];
    const float* sinks = (const float*)op.p[7];
    const int nh = op.i[0];
    constexpr int hd = 128;
    for (int64_t u = c.gw; u < (int64_t)c.nb * nh; u += c.GW) {
        const int h = (int)(u % nh), b = (int)(u / nh);
        int64_t cb;
        int n_cells = dattn_cells(op, c, b, cb);
        int ch;
        if (op.i[5]) {
            n_cells = dattn_cells(op, c, 0, cb);
            ch = att_chunk_blk(n_cells, 1, op.i[1], gridDim.x);
        } else {
            ch = att_chunk(n_cells, PNB, nh, c.GW);
        }
        const int ns = (n_cells + ch - 1) / ch;
        const float* src = part + ((int64_t)b * nh + h) * ATT_SPL * (hd + 2);
        float w[ATT_SPL];
        const float L = dattn_ext_merge_weights(src, ns, sinks, h, w);
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const int e = c.lane + 32 * k;
            float a = 0;
#pragma unroll
            for (int s = 0; s < ATT_SPL; s++)
                if (s < ns) a += w[s] * src[s * (hd + 2) + e];
            const float ov = a / L;
            o[((int64_t)b * nh + h) * hd + e] = ov;
            wave_q8(ov, ((int64_t)b * nh + h) * hd + e, q8, meta);
        }
    }
}

// Standalone quantize for drafter-only profiles
__device__ __noinline__ void op_dquant(const MegaOp& op, const Ctx& c) {
    const float* x = (const float*)op.p[0];
    int8_t* q = (int8_t*)op.p[1];
    Q8Meta* meta = (Q8Meta*)op.p[2];
    const int n = op.i[0];
    for (int64_t u = c.gw; u < (int64_t)c.nb * (n / 32); u += c.GW) {
        const int64_t i = u * 32 + c.lane;
        wave_q8(x[i], i, q, meta);
    }
}

// Drafter RMSNorm with NVFP4 input scale f[1] and optional anchor ring write p[5] (i[1] rows) at (pos - commit + b)
__device__ __noinline__ void op_dnorm(const MegaOp& op, const Ctx& c) {
    const float* x = (const float*)op.p[0];
    const float* w = (const float*)op.p[1];
    float* out = (float*)op.p[2];
    int8_t* q = (int8_t*)op.p[3];
    Q8Meta* meta = (Q8Meta*)op.p[4];
    float* ring = (float*)op.p[5];
    const int n = op.i[0], ring_rows = op.i[1];
    const float in_sc = op.f[1];
    const int64_t p0 = c.pos - c.P->commit;
    for (int b = 0; b < c.nb; b++) {
        const float* xb = x + (int64_t)b * n;
        float ss = 0;
        for (int i = threadIdx.x; i < n; i += THREADS) {
            const float v = xb[i] * in_sc;
            ss += v * v;
        }
        const float scale = rsqrtf(block_sum(ss, c.sm) / n + op.f[0]);
        float* rdst = (ring && ring_rows > 0) ? ring + ((p0 + b) % ring_rows) * (int64_t)n : nullptr;
        for (int64_t j = c.gt; j < n; j += c.GT) {
            const float o = xb[j] * in_sc * scale * w[j];
            out[(int64_t)b * n + j] = o;
            if (rdst) rdst[j] = o;
            if (q) wave_q8(o, (int64_t)b * n + j, q, meta);
        }
    }
}

// Drafter SwiGLU with per-tensor NVFP4 scales: f[0] = gate_scale, f[1] = up_scale
__device__ __noinline__ void op_dswiglu(const MegaOp& op, const Ctx& c) {
    const float* g = (const float*)op.p[0];
    const float* u = (const float*)op.p[1];
    float* out = (float*)op.p[2];
    int8_t* q = (int8_t*)op.p[3];
    Q8Meta* meta = (Q8Meta*)op.p[4];
    const float g_sc = op.f[0], u_sc = op.f[1];
    for (int64_t w = c.gw; w < (int64_t)c.nb * (op.i[0] / 32); w += c.GW) {
        const int64_t i = w * 32 + c.lane;
        const float a = silu_f(g[i] * g_sc) * (u[i] * u_sc);
        out[i] = a;
        wave_q8(a, i, q, meta);
    }
}

using dbf8 = __bf16 __attribute__((ext_vector_type(8)));
using df8 = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ dbf8 dbf16_x8(const float* p) {
    const float4 a = reinterpret_cast<const float4*>(p)[0], b = reinterpret_cast<const float4*>(p)[1];
    return dbf8{(__bf16)a.x, (__bf16)a.y, (__bf16)a.z, (__bf16)a.w, (__bf16)b.x, (__bf16)b.y, (__bf16)b.z, (__bf16)b.w};
}

struct Dbf16Mat {
    const float* x;
    const uint16_t* w;
    float* y;
    int in, rows;
};

// One 16-row tile of Y[nb][rows] = X[nb][in] * W[rows][in]^T via gfx1200 BF16 WMMA (single read of W across all nb)
__device__ __forceinline__ void dbf16_wmma_tile(const Dbf16Mat& m, const Ctx& c, int64_t tile) {
    const int r = c.lane & 15, g = c.lane >> 4;
    const int64_t row = tile * 16 + r;
    const uint16_t* wr = m.w + std::min<int64_t>(row, (int64_t)m.rows - 1) * m.in + 8 * g;
    const float* xr = m.x + (int64_t)min(r, c.nb - 1) * m.in + 8 * g;
    df8 acc = {};
    for (int k = 0; k < m.in; k += 32) {
        const dbf8 b0 = *reinterpret_cast<const dbf8*>(wr + k);
        const dbf8 b1 = *reinterpret_cast<const dbf8*>(wr + k + 16);
        const dbf8 a0 = dbf16_x8(xr + k);
        const dbf8 a1 = dbf16_x8(xr + k + 16);
        acc = tona::gpu::wmma_bf16_w32(a0, b0, acc);
        acc = tona::gpu::wmma_bf16_w32(a1, b1, acc);
    }
    if (row < m.rows) {
#pragma unroll
        for (int e = 0; e < 8; e++)
            if (8 * g + e < c.nb) m.y[(int64_t)(8 * g + e) * m.rows + row] = acc[e];
    }
}

// Deterministic 1-pass F32 BF16 dot for one output row across all nb tokens (matches row_bf16 rounding, 1 read of W)
__device__ __forceinline__ void dbf16_det_row(const Dbf16Mat& m, const Ctx& c, int64_t row) {
    const uint4* wr = reinterpret_cast<const uint4*>(m.w + row * m.in);
    const int n_chunks = m.in / 8;
    float acc[BMAX] = {};
    for (int ch = c.lane; ch < n_chunks; ch += WAVE) {
        const uint4 v = wr[ch];
        const float wv[8] = {__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u),
                             __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u),
                             __uint_as_float(v.z << 16), __uint_as_float(v.z & 0xffff0000u),
                             __uint_as_float(v.w << 16), __uint_as_float(v.w & 0xffff0000u)};
        for (int b = 0; b < c.nb; b++) {
            const float4 x0 = reinterpret_cast<const float4*>(m.x + (int64_t)b * m.in)[2 * ch];
            const float4 x1 = reinterpret_cast<const float4*>(m.x + (int64_t)b * m.in)[2 * ch + 1];
            acc[b] += wv[0] * x0.x + wv[1] * x0.y + wv[2] * x0.z + wv[3] * x0.w;
            acc[b] += wv[4] * x1.x + wv[5] * x1.y + wv[6] * x1.z + wv[7] * x1.w;
        }
    }
    for (int b = 0; b < c.nb; b++) {
        const float s = wave_sum(acc[b]);
        if (c.lane == 0) m.y[(int64_t)b * m.rows + row] = s;
    }
}

// Fused BF16 matmul for up to 3 matrices sharing X (p[0] = x, p[1..6] = (w0,y0,w1,y1,w2,y2), i[0] = in, i[1..3] =
// rows0..2; in % 32 == 0, rows % 16 == 0). Uses gfx1200 BF16 WMMA on wide passes and 1-pass F32 when deterministic.
__device__ __noinline__ void op_dbf16_mv(const MegaOp& op, const Ctx& c) {
    const float* x = (const float*)op.p[0];
    const uint16_t* ws[3] = {(const uint16_t*)op.p[1], (const uint16_t*)op.p[3], (const uint16_t*)op.p[5]};
    float* ys[3] = {(float*)op.p[2], (float*)op.p[4], (float*)op.p[6]};
    const int in = op.i[0], rs[3] = {op.i[1], op.i[2], op.i[3]};
    const bool wide = c.P->wide_min > 0 && c.nb >= c.P->wide_min;
    const int64_t div = wide ? 16 : 1;
    const int64_t u0 = rs[0] / div, u1 = rs[1] / div, tot = u0 + u1 + rs[2] / div;
    for (int64_t u = c.gw; u < tot; u += c.GW) {
        const int idx = u < u0 ? 0 : (u < u0 + u1 ? 1 : 2);
        const int64_t loc = idx == 0 ? u : (idx == 1 ? u - u0 : u - u0 - u1);
        const Dbf16Mat mat{x, ws[idx], ys[idx], in, rs[idx]};
        if (wide)
            dbf16_wmma_tile(mat, c, loc);
        else
            dbf16_det_row(mat, c, loc);
    }
}

__device__ __forceinline__ bool dispatch_draft_ext(const MegaOp& op, const Ctx& c) {
    switch (op.kind) {
        case OP_QUANT:
            op_dquant(op, c);
            return true;
        case OP_NORM:
            op_dnorm(op, c);
            return true;
        case OP_SWIGLU:
            op_dswiglu(op, c);
            return true;
        case OP_DCONV:
            op_dconv_ext(op, c);
            return true;
        case OP_DQK:
            op_dqk_ext(op, c);
            return true;
        case OP_DATTN:
            op_dattn_ext(op, c);
            return true;
        case OP_DATTN_SPLIT:
            op_dattn_split(op, c);
            return true;
        case OP_DATTN_MERGE:
            op_dattn_merge_ext(op, c);
            return true;
        case OP_DATTN_WMMA:
            op_dattn_wmma(op, c);
            return true;
        case OP_DBF16_MV:
            op_dbf16_mv(op, c);
            return true;
        default:
            return false;
    }
}

}  // namespace
}  // namespace tona::gpu
