// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "backends/hip/kernels/wmma_f16.h"
// Chunked WY/UT Gated DeltaNet prefill on WMMA (BT = 32, DS = 128).
// Based on Gated DeltaNet (arXiv:2412.06464), Gated DeltaNet-2 (arXiv:2605.22791), and FlashQLA:
//   L[t,s] = beta[t] * exp(G[t] - G[s]) * (k_t . k_s)   for s < t
//   T = (I + L)^{-1}                                     (exact FP32 1-wave barrier-free triangular inverse)
//   W = T * (diag(beta * exp(G)) * K),  U = T * (diag(beta) * V)
//   M[t,s] = exp(G[t] - G[s]) * (q_t . k_s)             for s <= t
//   Kt_dec[k,t] = exp(G[31] - G[t]) * k_t[k]
//   Delta = U - W * S_prev,  O = (Q_dec * S_prev + M * Delta) / sqrt(128)
//   S_next = exp(G[31]) * S_prev + Kt_dec * Delta
// k_dn_wy_scan keeps S[8], sf[8], and Delta[2] entirely in registers (0 B LDS, 0 barriers).
// Scratch (W, U, M, Kt_dec, G) reuses the dead b.qkv buffer (zero extra arena VRAM).
#include "backends/hip/kernels/prefill_dev.h"
#include "backends/hip/kernels/prefill_kernels.h"

namespace tona::gpu {

namespace {

constexpr int WY_BT = 32;
constexpr int WY_PREP_TPB = 128;       // 4 waves (2 x 2 tiles of 16)
constexpr int WY_SCAN_TPB = 128;       // 4 waves (4 x 16 = 64 V-cols per block)
constexpr int WY_LDK = DS + 8;         // 136 halves
constexpr int WY_LDT = WY_BT + 8;      // 40 halves
constexpr int WY_LDF = WY_BT + 4;      // 36 floats
constexpr int WY_XT_SZ = DS * WY_LDT;  // 5120 halves (10240 B)

struct WyPtrs {
    _Float16* W;   // [nv][n_wy][DS]
    _Float16* U;   // [nv][n_wy][DS]
    _Float16* Kt;  // [nv][nc][DS][32]
    _Float16* M;   // [nv][nc][32][32]
    float* G;      // [nv][n_wy]
};

__device__ __forceinline__ WyPtrs wy_ptrs(const DnWyArgs& a) {
    const int64_t n_wy = (int64_t)a.nc * WY_BT;
    const int64_t wu_elems = (int64_t)a.nv * n_wy * DS;
    const int64_t m_elems = (int64_t)a.nv * a.nc * WY_BT * WY_BT;
    _Float16* base = reinterpret_cast<_Float16*>(a.scratch);
    _Float16* W = base;
    _Float16* U = W + wu_elems;
    _Float16* Kt = U + wu_elems;
    _Float16* M = Kt + wu_elems;
    float* G = reinterpret_cast<float*>(M + m_elems);
    return {W, U, Kt, M, G};
}

__device__ __forceinline__ half8 load_f4x2_scaled(const float* p, float sc) {
    const float4 a = *reinterpret_cast<const float4*>(p);
    const float4 b = *reinterpret_cast<const float4*>(p + 4);
    return {(_Float16)(a.x * sc), (_Float16)(a.y * sc), (_Float16)(a.z * sc), (_Float16)(a.w * sc),
            (_Float16)(b.x * sc), (_Float16)(b.y * sc), (_Float16)(b.z * sc), (_Float16)(b.w * sc)};
}

// Load [32 x 128] floats from conv (row stride ch, offset col0) to f16 LDS [32][WY_LDK]
__device__ __forceinline__ void wy_load_32x128(const float* conv, int ch, int t0, int col0, _Float16* dst) {
    const int tid = threadIdx.x;
#pragma unroll 1
    for (int it = 0; it < 8; it++) {
        const int idx = tid + it * WY_PREP_TPB;  // 0 .. 1023 (float4 units)
        const int r = idx >> 5, c4 = (idx & 31) * 4;
        const float4 v = *reinterpret_cast<const float4*>(conv + (int64_t)(t0 + r) * ch + col0 + c4);
        dst[r * WY_LDK + c4 + 0] = (_Float16)v.x;
        dst[r * WY_LDK + c4 + 1] = (_Float16)v.y;
        dst[r * WY_LDK + c4 + 2] = (_Float16)v.z;
        dst[r * WY_LDK + c4 + 3] = (_Float16)v.w;
    }
}

// Compute 32x32 Gram matrix A[32][128] * B[32][128]^T across 4 waves (2 x 2 tiles of 16x16)
__device__ __forceinline__ float8 wy_gram_32x32(const _Float16* A, const _Float16* B) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int wr = (wave >> 1) * 16, wc = (wave & 1) * 16;
    const int r16 = lane & 15, kh = (lane >> 4) * 8;
    float8 acc = {};
#pragma unroll 2
    for (int kk = 0; kk < DS; kk += 16) {
        const half8 av = *reinterpret_cast<const half8*>(&A[(wr + r16) * WY_LDK + kk + kh]);
        const half8 bv = *reinterpret_cast<const half8*>(&B[(wc + r16) * WY_LDK + kk + kh]);
        acc = wmma_f16_w32(av, bv, acc);
    }
    return acc;
}

// Compute 32x128 product Ts[32][32] * Xt[128][32]^T and flush via staging LDS with coalesced 16-byte half8 stores
__device__ __forceinline__ void wy_mul_32x128(const _Float16* Ts, const _Float16* Xt, _Float16* stg,
                                              _Float16* out_row) {
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wr = (wave >> 1) * 16, wc = (wave & 1) * 64;
    const int r16 = lane & 15, kh = (lane >> 4) * 8;
#pragma unroll 1
    for (int g2 = 0; g2 < 2; g2++) {
        float8 acc[2] = {};
#pragma unroll
        for (int kk = 0; kk < WY_BT; kk += 16) {
            const half8 av = *reinterpret_cast<const half8*>(&Ts[(wr + r16) * WY_LDT + kk + kh]);
#pragma unroll
            for (int jj = 0; jj < 2; jj++) {
                const half8 bv =
                    *reinterpret_cast<const half8*>(&Xt[(wc + (g2 * 2 + jj) * 16 + r16) * WY_LDT + kk + kh]);
                acc[jj] = wmma_f16_w32(av, bv, acc[jj]);
            }
        }
#pragma unroll
        for (int jj = 0; jj < 2; jj++) {
            const int col = wc + (g2 * 2 + jj) * 16 + r16;
#pragma unroll
            for (int e = 0; e < 8; e++) stg[(wr + kh + e) * WY_LDK + col] = (_Float16)acc[jj][e];
        }
    }
    lds_sync();
#pragma unroll
    for (int it = 0; it < 4; it++) {
        const int idx = tid + it * WY_PREP_TPB, r = idx >> 4, c8 = (idx & 15) * 8;
        *reinterpret_cast<half8*>(&out_row[r * DS + c8]) = *reinterpret_cast<const half8*>(&stg[r * WY_LDK + c8]);
    }
}

struct PrepSmem {
    _Float16 Ks[WY_BT * WY_LDK];  // 8704 B
    union {
        _Float16 Qs[WY_BT * WY_LDK];  // 8704 B
        struct {
            float Lm[WY_BT * WY_LDF];  // 4608 B
            float Tm[WY_BT * WY_LDF];  // 4608 B
        } tr;
        struct {
            _Float16 Ts[WY_BT * WY_LDT];  // 2560 B
            _Float16 Xt[WY_XT_SZ];        // 10240 B
        } mm;
    } u;
    float beta[WY_BT], G[WY_BT];
};

// Load beta, g, compute cumulative log-decay G[0..31] in wave 0 (barrier-free scan), store G
__device__ __forceinline__ void wy_prep_gates(const DnWyArgs& a, const WyPtrs& p, PrepSmem& sm, int c, int j) {
    const int tid = threadIdx.x, t0 = c * WY_BT;
    if (tid < WY_BT) {
        const float bl = a.ba[(int64_t)(t0 + tid) * 2 * a.nv + j];
        const float al = a.ba[(int64_t)(t0 + tid) * 2 * a.nv + a.nv + j];
        const float xa = al + a.dt_bias[j];
        float g = (xa > 20.0f ? xa : log1pf(expf(xa))) * a.A[j];
#pragma unroll
        for (int off = 1; off < WY_BT; off <<= 1) {
            const float up = __shfl_up(g, off, WAVE);
            if (tid >= off) g += up;
        }
        sm.beta[tid] = sigm(bl);
        sm.G[tid] = g;
        p.G[(int64_t)j * a.nc * WY_BT + t0 + tid] = g;
    }
}

// 2x2 block Schur inverse of 32x32 unit lower-triangular (I + L):
//   T00 = (I + L00)^{-1} (wave 0), T11 = (I + L11)^{-1} (wave 1) in parallel (15 steps each, FP32)
//   T10 = -(T11 * L10) * T00 in FP32 across all 4 waves (each thread computes 2 elements of 16x16)
__device__ __forceinline__ void wy_schur_inv32(const float* Lm, float* Tm) {
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    if (wave < 2 && lane < 16) {
        const int b = wave * 16, s = b + lane;
#pragma unroll 1
        for (int t = 0; t < 16; t++) Tm[(b + t) * WY_LDF + s] = t == lane ? 1.0f : 0.0f;
#pragma unroll 1
        for (int t = 1; t < 16; t++) {
            if (lane < t) {
                float acc = Lm[(b + t) * WY_LDF + s];
#pragma unroll 1
                for (int k = lane + 1; k < t; k++) acc += Lm[(b + t) * WY_LDF + b + k] * Tm[(b + k) * WY_LDF + s];
                Tm[(b + t) * WY_LDF + s] = -acc;
            }
        }
    }
    lds_sync();
    // P = T11 * L10 (16x16), stored temporarily in upper-right quadrant Tm[0..15][16..31]
    for (int idx = tid; idx < 256; idx += WY_PREP_TPB) {
        const int r = idx >> 4, c = idx & 15;
        float acc = 0;
#pragma unroll 4
        for (int k = 0; k <= r; k++) acc += Tm[(16 + r) * WY_LDF + 16 + k] * Lm[(16 + k) * WY_LDF + c];
        Tm[r * WY_LDF + 16 + c] = acc;
    }
    lds_sync();
    // T10 = -P * T00 (16x16), and zero upper-right quadrant after reading P
    float t10[2];
    for (int it = 0; it < 2; it++) {
        const int idx = tid + it * WY_PREP_TPB, r = idx >> 4, c = idx & 15;
        float acc = 0;
#pragma unroll 4
        for (int k = c; k < 16; k++) acc += Tm[r * WY_LDF + 16 + k] * Tm[k * WY_LDF + c];
        t10[it] = -acc;
    }
    lds_sync();
    for (int it = 0; it < 2; it++) {
        const int idx = tid + it * WY_PREP_TPB, r = idx >> 4, c = idx & 15;
        Tm[(16 + r) * WY_LDF + c] = t10[it];
        Tm[r * WY_LDF + 16 + c] = 0.0f;
    }
}

__device__ __forceinline__ void wy_store_kt_dec(PrepSmem& sm, _Float16* Ktdst) {
    const int tid = threadIdx.x;
    const float glast = sm.G[WY_BT - 1];
    for (int idx = tid; idx < WY_BT * DS; idx += WY_PREP_TPB) {
        const int t = idx & 31, d = idx >> 5;
        sm.u.mm.Xt[d * WY_LDT + t] = (_Float16)((float)sm.Ks[t * WY_LDK + d] * __expf(glast - sm.G[t]));
    }
    lds_sync();
#pragma unroll
    for (int it = 0; it < 4; it++) {
        const int idx = tid + it * WY_PREP_TPB, d = idx >> 2, c8 = (idx & 3) * 8;
        *reinterpret_cast<half8*>(&Ktdst[d * WY_BT + c8]) =
            *reinterpret_cast<const half8*>(&sm.u.mm.Xt[d * WY_LDT + c8]);
    }
    lds_sync();
}

// Kernel 1: per (V-head j, chunk c), compute M, W, U, Kt_dec, G in parallel (~21.5 KB LDS, 4 waves).
// blockIdx.x = j (V-head), blockIdx.y = c (chunk) so all V-heads of chunk c share K and Q hot in L2 cache.
__global__ void __launch_bounds__(WY_PREP_TPB, 4) k_dn_wy_prep(DnWyArgs a) {
    __shared__ __attribute__((aligned(16))) PrepSmem sm;
    const int j = blockIdx.x, c = blockIdx.y, kh = j % a.nk, t0 = c * WY_BT;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wr = (wave >> 1) * 16, wc = (wave & 1) * 16, r16 = lane & 15, kh8 = (lane >> 4) * 8;
    const WyPtrs p = wy_ptrs(a);
    wy_prep_gates(a, p, sm, c, j);
    wy_load_32x128(a.conv, a.ch, t0, a.kd + kh * DS, sm.Ks);
    wy_load_32x128(a.conv, a.ch, t0, kh * DS, sm.u.Qs);
    lds_sync();
    // 1. M = tril(exp(G[t] - G[s]) * Q * K^T), staged via u.mm.Ts for coalesced 16-byte half8 stores
    const float8 qk = wy_gram_32x32(sm.u.Qs, sm.Ks);
    lds_sync();
    _Float16* Mdst = p.M + ((int64_t)j * a.nc + c) * WY_BT * WY_BT;
    const int s_col = wc + r16;
#pragma unroll
    for (int e = 0; e < 8; e++) {
        const int t = wr + kh8 + e;
        sm.u.mm.Ts[t * WY_LDT + s_col] =
            s_col <= t ? (_Float16)(__expf(sm.G[t] - sm.G[s_col]) * qk[e]) : (_Float16)0.0f;
    }
    lds_sync();
    {
        const int r = tid >> 2, c8 = (tid & 3) * 8;
        *reinterpret_cast<half8*>(&Mdst[r * WY_BT + c8]) =
            *reinterpret_cast<const half8*>(&sm.u.mm.Ts[r * WY_LDT + c8]);
    }
    lds_sync();
    // 2. L = strictly_tril(beta[t] * exp(G[t] - G[s]) * K * K^T)
    const float8 kk = wy_gram_32x32(sm.Ks, sm.Ks);
#pragma unroll
    for (int e = 0; e < 8; e++) {
        const int t = wr + kh8 + e;
        sm.u.tr.Lm[t * WY_LDF + s_col] = s_col < t ? sm.beta[t] * __expf(sm.G[t] - sm.G[s_col]) * kk[e] : 0.0f;
    }
    lds_sync();
    // 3. Exact FP32 2x2 block Schur inverse in LDS Tm -> Ts
    wy_schur_inv32(sm.u.tr.Lm, sm.u.tr.Tm);
    lds_sync();
    for (int idx = tid; idx < WY_BT * WY_BT; idx += WY_PREP_TPB) {
        const int t = idx >> 5, s = idx & 31;
        sm.u.mm.Ts[t * WY_LDT + s] = (_Float16)sm.u.tr.Tm[t * WY_LDF + s];
    }
    lds_sync();
    // 4. Write Kt_dec[128][32] via coalesced half8 stores and build Xt = (diag(beta * exp(G)) * K)^T in LDS for W
    wy_store_kt_dec(sm, p.Kt + ((int64_t)j * a.nc + c) * DS * WY_BT);
    for (int idx = tid; idx < WY_BT * DS; idx += WY_PREP_TPB) {
        const int t = idx & 31, d = idx >> 5;
        sm.u.mm.Xt[d * WY_LDT + t] = (_Float16)((float)sm.Ks[t * WY_LDK + d] * sm.beta[t] * __expf(sm.G[t]));
    }
    lds_sync();
    const int64_t wu_off = ((int64_t)j * a.nc * WY_BT + t0) * DS;
    wy_mul_32x128(sm.u.mm.Ts, sm.u.mm.Xt, sm.Ks, p.W + wu_off);
    lds_sync();
    // 5. U = Ts * (diag(beta) * V)
    const int v_col = 2 * a.kd + j * DS;
#pragma unroll 1
    for (int it = 0; it < 8; it++) {
        const int idx = tid + it * WY_PREP_TPB, t = idx >> 5, d4 = (idx & 31) * 4;
        const float4 v = *reinterpret_cast<const float4*>(a.conv + (int64_t)(t0 + t) * a.ch + v_col + d4);
        const float bt = sm.beta[t];
        sm.u.mm.Xt[(d4 + 0) * WY_LDT + t] = (_Float16)(v.x * bt);
        sm.u.mm.Xt[(d4 + 1) * WY_LDT + t] = (_Float16)(v.y * bt);
        sm.u.mm.Xt[(d4 + 2) * WY_LDT + t] = (_Float16)(v.z * bt);
        sm.u.mm.Xt[(d4 + 3) * WY_LDT + t] = (_Float16)(v.w * bt);
    }
    lds_sync();
    wy_mul_32x128(sm.u.mm.Ts, sm.u.mm.Xt, sm.Ks, p.U + wu_off);
}

__device__ __forceinline__ void wy_load_state(const float* st, int kh, float8 (&S)[8]) {
#pragma unroll
    for (int k16 = 0; k16 < 8; k16++)
#pragma unroll
        for (int e = 0; e < 8; e++) S[k16][e] = st[(k16 * 16 + kh + e) * DS];
}

__device__ __forceinline__ void wy_store_state(float* st, int kh, const float8 (&S)[8]) {
#pragma unroll
    for (int k16 = 0; k16 < 8; k16++)
#pragma unroll
        for (int e = 0; e < 8; e++) st[(k16 * 16 + kh + e) * DS] = S[k16][e];
}

__device__ __forceinline__ void wy_state_to_f16(const float8 (&S)[8], half8 (&sf)[8]) {
#pragma unroll
    for (int k16 = 0; k16 < 8; k16++)
#pragma unroll
        for (int e = 0; e < 8; e++) sf[k16][e] = (_Float16)S[k16][e];
}

__device__ __forceinline__ void wy_scan_update_state(const _Float16* Ktc, const half8 (&dreg)[2], float cdec, int r16,
                                                     int kh, float8 (&S)[8]) {
#pragma unroll
    for (int k16 = 0; k16 < 8; k16++) {
#pragma unroll
        for (int e = 0; e < 8; e++) S[k16][e] *= cdec;
        const _Float16* kr = Ktc + (k16 * 16 + r16) * WY_BT;
#pragma unroll
        for (int ti = 0; ti < 2; ti++) {
            const half8 kv = *reinterpret_cast<const half8*>(kr + ti * 16 + kh);
            S[k16] = wmma_f16_w32(kv, dreg[ti], S[k16]);
        }
    }
}

// Kernel 2: zero-LDS, zero-barrier recurrent state loop per (V-head j, V-half vh).
// Each of the 4 waves owns 16 V-cols x all 128 K-rows in float8 S[8], keeping S, sf, and Delta in registers.
// spill-limit: tona::gpu::k_dn_wy_scan vgpr=33 sgpr=0 scratch=136: 33 VGPRs spill with ROCm 7.2.1 on gfx1101, cause not
// analyzed
__global__ void __launch_bounds__(WY_SCAN_TPB) k_dn_wy_scan(DnWyArgs a) {
    const int j = blockIdx.x, vh = blockIdx.y, kh_idx = j % a.nk;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int r16 = lane & 15, kh = (lane >> 4) * 8;
    const int v = vh * 64 + wave * 16 + r16;
    const WyPtrs p = wy_ptrs(a);
    float* st = a.state + (int64_t)j * DS * DS + v;
    float8 S[8];
    wy_load_state(st, kh, S);
    const int vd = a.nv * DS;
    const float inv_s = rsqrtf((float)DS);
    const int64_t n_wy = (int64_t)a.nc * WY_BT;
    const float* G_head = p.G + (int64_t)j * n_wy;
    for (int c = 0; c < a.nc; c++) {
        const int t0 = c * WY_BT;
        const int64_t wu_off = ((int64_t)j * n_wy + t0) * DS;
        const _Float16* Wc = p.W + wu_off;
        const _Float16* Uc = p.U + wu_off;
        const _Float16* Mc = p.M + ((int64_t)j * a.nc + c) * WY_BT * WY_BT;
        const _Float16* Ktc = p.Kt + ((int64_t)j * a.nc + c) * DS * WY_BT;
        half8 sf[8];
        wy_state_to_f16(S, sf);
        // 1. Delta[2] = U - W * S (kept in registers in exact B-operand layout!)
        half8 dreg[2];
#pragma unroll
        for (int ti = 0; ti < 2; ti++) {
            float8 ws = {};
            const _Float16* wr = Wc + (ti * 16 + r16) * DS;
#pragma unroll
            for (int k16 = 0; k16 < 8; k16++) {
                const half8 wv = *reinterpret_cast<const half8*>(wr + k16 * 16 + kh);
                ws = wmma_f16_w32(wv, sf[k16], ws);
            }
#pragma unroll
            for (int e = 0; e < 8; e++) dreg[ti][e] = (_Float16)((float)Uc[(ti * 16 + kh + e) * DS + v] - ws[e]);
        }
        // 2. O = (Q_dec * S + M * Delta) / sqrt(128)
#pragma unroll
        for (int to = 0; to < 2; to++) {
            float8 oa = {};
            const float eg = __expf(G_head[t0 + to * 16 + r16]);
            const float* qr = a.conv + (int64_t)(t0 + to * 16 + r16) * a.ch + kh_idx * DS;
#pragma unroll
            for (int k16 = 0; k16 < 8; k16++) oa = wmma_f16_w32(load_f4x2_scaled(qr + k16 * 16 + kh, eg), sf[k16], oa);
            const _Float16* mr = Mc + (to * 16 + r16) * WY_BT;
#pragma unroll
            for (int ti = 0; ti < 2; ti++) {
                const half8 mv = *reinterpret_cast<const half8*>(mr + ti * 16 + kh);
                oa = wmma_f16_w32(mv, dreg[ti], oa);
            }
#pragma unroll
            for (int e = 0; e < 8; e++) a.raw[(int64_t)(t0 + to * 16 + kh + e) * vd + j * DS + v] = oa[e] * inv_s;
        }
        // 3. S = exp(G[31]) * S + Kt_dec * Delta
        wy_scan_update_state(Ktc, dreg, __expf(G_head[t0 + WY_BT - 1]), r16, kh, S);
    }
    wy_store_state(st, kh, S);
}

}  // namespace

void launch_dn_wy(const DnWyArgs& a, hipStream_t st) {
    if (a.nc <= 0) return;
    k_dn_wy_prep<<<dim3(a.nv, a.nc), WY_PREP_TPB, 0, st>>>(a);
    k_dn_wy_scan<<<dim3(a.nv, 2), WY_SCAN_TPB, 0, st>>>(a);
}

}  // namespace tona::gpu
