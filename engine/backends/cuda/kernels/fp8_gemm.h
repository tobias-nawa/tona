// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Ada/Blackwell (sm_89+) FP8 E4M3 tensor-core GEMM with F32 accumulation and per-row dynamic scaling:
// y[n_tok][out_rows] = (x8[n_tok][k] * W8[out_rows][k]^T) * sx[t] * sw[n].
// Uses mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 (2x GeForce FP16-F32 rate, zero FP16 overflow)
// plus single-pass shared-memory weight dequant->FP8 and activation FP16/FP32->FP8 converters.
#pragma once
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "backends/cuda/fp8_limits.h"
#include "backends/cuda/kernels/dequant_q8.h"
#include "backends/cuda/kernels/dequant_q8_iq1.h"
#include "backends/cuda/kernels/flash_attn_tc.h"

namespace tona::cuda {

constexpr int kFp8Bk = 128;  // 128 E4M3 bytes per K chunk (4 x k32 steps)

struct Fp8GemmArgs {
    const uint8_t* x8;  // [n_tok, k] E4M3
    const float* sx;    // [n_tok] row scales
    const uint8_t* w8;  // [out_rows, k] E4M3
    const float* sw;    // [out_rows] row scales
    float* y;           // [n_tok, out_rows] F32
    int n_tok, out_rows, k;
};

__device__ __forceinline__ int fp8_swz(int row, int col) { return (row << 7) | (col ^ ((row & 7) << 4)); }

__device__ __forceinline__ float fp8_block_max(float v, float* smem) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (tid == 0) {
        float m = 0.0f;
        const int nw = blockDim.x >> 5;
        for (int w = 0; w < nw; ++w) m = fmaxf(m, smem[w]);
        smem[0] = m;
    }
    __syncthreads();
    const float out = smem[0];
    __syncthreads();
    return out;
}

template <int BM, int BN, int MTW, int NTW>
struct Fp8Shape {
    static constexpr int WM = BM / (16 * MTW), WN = BN / (8 * NTW), MT = MTW, NT = NTW, THREADS = 32 * WM * WN;
    static_assert(BM % (16 * MTW) == 0 && BN % (8 * NTW) == 0 && NTW % 2 == 0, "fp8 tile shape");
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ __forceinline__ uint16_t cvt_f32x2_e4m3(float a, float b) {
    return static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ void fp8_mma_m16n8k32(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

template <int BM, int BN, int MTW, int NTW>
__device__ __forceinline__ void fp8_mma_tile(const uint8_t* s_a, const uint8_t* s_w, float (&acc)[MTW][NTW][4]) {
    constexpr int WM = Fp8Shape<BM, BN, MTW, NTW>::WM, MT = MTW, NT = NTW;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wm = warp % WM, wn = warp / WM;
#pragma unroll
    for (int ks = 0; ks < kFp8Bk; ks += 32) {
        uint32_t af[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
            kern::tc_ldm_x4(
                af[mt], kern::tc_smem_u32(&s_a[fp8_swz((wm * MT + mt) * 16 + (lane & 15), ks + ((lane >> 4) << 4))]));
#pragma unroll
        for (int nt = 0; nt < NT; nt += 2) {
            uint32_t bf[4];
            const int row = (wn * NT + nt + (lane >> 4)) * 8 + (lane & 7), col = ks + (((lane >> 3) & 1) << 4);
            kern::tc_ldm_x4(bf, kern::tc_smem_u32(&s_w[fp8_swz(row, col)]));
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                fp8_mma_m16n8k32(acc[mt][nt], af[mt], reinterpret_cast<const uint32_t (&)[2]>(bf[0]));
                fp8_mma_m16n8k32(acc[mt][nt + 1], af[mt], reinterpret_cast<const uint32_t (&)[2]>(bf[2]));
            }
        }
    }
}

template <int BM, int BN, int MTW, int NTW>
__device__ __forceinline__ void fp8_store_tile(const Fp8GemmArgs& a, int m0, int n0, const float (&acc)[MTW][NTW][4]) {
    constexpr int WM = Fp8Shape<BM, BN, MTW, NTW>::WM, MT = MTW, NT = NTW;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, wm = warp % WM, wn = warp / WM;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int m = m0 + (wm * MT + mt) * 16 + (lane >> 2) + r * 8;
            if (m >= a.n_tok) continue;
            const float sxm = a.sx[m];
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int col = n0 + (wn * NT + nt) * 8 + (lane & 3) * 2;
                float* dst = &a.y[static_cast<int64_t>(m) * a.out_rows + col];
                if (col + 1 < a.out_rows && (a.out_rows & 1) == 0) {
                    *reinterpret_cast<float2*>(dst) = {acc[mt][nt][r * 2] * sxm * a.sw[col],
                                                       acc[mt][nt][r * 2 + 1] * sxm * a.sw[col + 1]};
                } else {
                    if (col < a.out_rows) dst[0] = acc[mt][nt][r * 2] * sxm * a.sw[col];
                    if (col + 1 < a.out_rows) dst[1] = acc[mt][nt][r * 2 + 1] * sxm * a.sw[col + 1];
                }
            }
        }
}
#endif

template <int BM, int BN, int MTW, int NTW, int ST>
static __global__ __launch_bounds__(Fp8Shape<BM, BN, MTW, NTW>::THREADS) void k_fp8_gemm(Fp8GemmArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr int THREADS = Fp8Shape<BM, BN, MTW, NTW>::THREADS;
    constexpr int A_ELEMS = BM * kFp8Bk, W_ELEMS = BN * kFp8Bk;
    extern __shared__ uint8_t raw[];
    uint8_t* sa = raw;
    uint8_t* sw = raw + ST * A_ELEMS;
    const int n0 = static_cast<int>(blockIdx.x) * BN, m0 = static_cast<int>(blockIdx.y) * BM;
    const int n_chunks = (a.k + kFp8Bk - 1) / kFp8Bk;

    auto load_chunk = [&](int ci, int st) {
        const int k0 = ci * kFp8Bk;
        uint8_t* s_a = sa + st * A_ELEMS;
        uint8_t* s_w = sw + st * W_ELEMS;
        for (int p = threadIdx.x; p < (BM * kFp8Bk) / 16; p += THREADS) {
            const int r = p >> 3, c = (p & 7) << 4;
            const int m = m0 + r;
            const uint32_t d = kern::tc_smem_u32(&s_a[fp8_swz(r, c)]);
            if (m < a.n_tok && k0 + c < a.k) {
                const int avail = min(16, a.k - (k0 + c));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                             :
                             : "r"(d), "l"(a.x8 + static_cast<int64_t>(m) * a.k + k0 + c), "r"(avail));
            } else {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" : : "r"(d), "l"(a.x8));
            }
        }
        for (int p = threadIdx.x; p < (BN * kFp8Bk) / 16; p += THREADS) {
            const int r = p >> 3, c = (p & 7) << 4;
            const int n = n0 + r;
            const uint32_t d = kern::tc_smem_u32(&s_w[fp8_swz(r, c)]);
            if (n < a.out_rows && k0 + c < a.k) {
                const int avail = min(16, a.k - (k0 + c));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                             :
                             : "r"(d), "l"(a.w8 + static_cast<int64_t>(n) * a.k + k0 + c), "r"(avail));
            } else {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" : : "r"(d), "l"(a.w8));
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };

    const int prime = min(ST - 1, n_chunks);
    for (int i = 0; i < prime; ++i) load_chunk(i, i);
    float acc[MTW][NTW][4] = {};
    for (int i = 0; i < n_chunks; ++i) {
        if (i + ST - 1 < n_chunks) {
            load_chunk(i + ST - 1, (i + ST - 1) % ST);
            asm volatile("cp.async.wait_group %0;\n" : : "n"(ST - 1));
        } else {
            asm volatile("cp.async.wait_all;\n");
        }
        __syncthreads();
        const int cur = i % ST;
        fp8_mma_tile<BM, BN, MTW, NTW>(sa + cur * A_ELEMS, sw + cur * W_ELEMS, acc);
        __syncthreads();
    }
    asm volatile("cp.async.wait_all;\n");
    fp8_store_tile<BM, BN, MTW, NTW>(a, m0, n0, acc);
#else
    (void)a;
#endif
}

template <int BM, int BN, int MTW, int NTW, int ST>
inline void launch_fp8_gemm_cfg(const Fp8GemmArgs& a, cudaStream_t st) {
    constexpr size_t smem = static_cast<size_t>(ST) * (BM + BN) * kFp8Bk;
    static bool configured = false;
    if (!configured && smem > 48 * 1024) {
        cudaFuncSetAttribute(k_fp8_gemm<BM, BN, MTW, NTW, ST>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(smem));
        configured = true;
    }
    const dim3 grid((a.out_rows + BN - 1) / BN, (a.n_tok + BM - 1) / BM);
    k_fp8_gemm<BM, BN, MTW, NTW, ST><<<grid, Fp8Shape<BM, BN, MTW, NTW>::THREADS, smem, st>>>(a);
}

inline void launch_fp8_gemm(const Fp8GemmArgs& a, cudaStream_t st) {
    if (a.n_tok <= 0 || a.out_rows <= 0 || a.k <= 0) return;
    if (a.n_tok <= 64) {
        launch_fp8_gemm_cfg<64, 64, 2, 4, 3>(a, st);
    } else if (a.out_rows >= 256 && a.n_tok >= 128) {
        launch_fp8_gemm_cfg<128, 128, 4, 4, 2>(a, st);
    } else {
        launch_fp8_gemm_cfg<128, 64, 2, 4, 3>(a, st);
    }
}

// Convert F16 rows [rows, k] -> E4M3 [rows, k] + per-row scale [rows] (k % 16 == 0).
static __global__ void k_f16_to_fp8_rows(const __half* __restrict__ in, uint8_t* __restrict__ out,
                                         float* __restrict__ scale, int rows, int k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const int row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float smem[8];
    const __half* src = in + static_cast<int64_t>(row) * k;
    uint8_t* dst = out + static_cast<int64_t>(row) * k;
    float amax = 0.0f;
    for (int i = threadIdx.x * 8; i < k; i += blockDim.x * 8) {
        const uint4 v = *reinterpret_cast<const uint4*>(src + i);
        const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(h[j]);
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    const float row_max = fp8_block_max(amax, smem);
    const float sc = row_max > 0.0f ? row_max * (1.0f / 448.0f) : 1.0f;
    const float inv = row_max > 0.0f ? 448.0f / row_max : 0.0f;
    if (threadIdx.x == 0) scale[row] = sc;
    for (int i = threadIdx.x * 16; i < k; i += blockDim.x * 16) {
        const uint4 v0 = *reinterpret_cast<const uint4*>(src + i);
        const uint4 v1 = *reinterpret_cast<const uint4*>(src + i + 8);
        const __half2* h0 = reinterpret_cast<const __half2*>(&v0);
        const __half2* h1 = reinterpret_cast<const __half2*>(&v1);
        uint16_t p[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f0 = __half22float2(h0[j]);
            const float2 f1 = __half22float2(h1[j]);
            p[j] = cvt_f32x2_e4m3(f0.x * inv, f0.y * inv);
            p[4 + j] = cvt_f32x2_e4m3(f1.x * inv, f1.y * inv);
        }
        *reinterpret_cast<uint4*>(dst + i) = *reinterpret_cast<const uint4*>(p);
    }
#else
    (void)in, (void)out, (void)scale, (void)rows, (void)k;
#endif
}

// Single-pass quantized row -> shared FP16 -> E4M3 + per-row scale (k % 32 == 0, k <= kMaxFp8DequantK).
template <uint32_t T>
static __global__ void k_dequant_q8_to_fp8(const uint8_t* __restrict__ w, uint8_t* __restrict__ out,
                                           float* __restrict__ scale, int64_t row_bytes, int rows, int k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const int row = blockIdx.x;
    if (row >= rows) return;
    extern __shared__ __half s_row[];
    __shared__ float smem[8];
    const uint8_t* rp = w + static_cast<int64_t>(row) * row_bytes;
    const int n_subs = k >> 5;
    float amax = 0.0f;
    for (int sub = threadIdx.x; sub < n_subs; sub += blockDim.x) {
        kern::Dec32 dec{};
        kern::decode_sub_q8<T>(rp, sub, dec);
        __half* dst = s_row + sub * 32;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float sc = (g < 2) ? dec.s_lo : dec.s_hi, bi = (g < 2) ? dec.b_lo : dec.b_hi;
            const uint32_t u0 = static_cast<uint32_t>(dec.w[2 * g]), u1 = static_cast<uint32_t>(dec.w[2 * g + 1]);
            auto dv = [&](uint32_t u, int sh) -> float {
                const float q = kern::is_u8_weight<T>() ? static_cast<float>((u >> sh) & 0xFFu)
                                                        : static_cast<float>(static_cast<int8_t>((u >> sh) & 0xFFu));
                const float v = kern::has_offset<T>() ? fmaf(sc, q, bi) : sc * q;
                amax = fmaxf(amax, fabsf(v));
                return v;
            };
            dst[g * 8 + 0] = __float2half_rn(dv(u0, 0)), dst[g * 8 + 1] = __float2half_rn(dv(u0, 8));
            dst[g * 8 + 2] = __float2half_rn(dv(u0, 16)), dst[g * 8 + 3] = __float2half_rn(dv(u0, 24));
            dst[g * 8 + 4] = __float2half_rn(dv(u1, 0)), dst[g * 8 + 5] = __float2half_rn(dv(u1, 8));
            dst[g * 8 + 6] = __float2half_rn(dv(u1, 16)), dst[g * 8 + 7] = __float2half_rn(dv(u1, 24));
        }
    }
    const float row_max = fp8_block_max(amax, smem);
    const float sc = row_max > 0.0f ? row_max * (1.0f / 448.0f) : 1.0f;
    const float inv = row_max > 0.0f ? 448.0f / row_max : 0.0f;
    if (threadIdx.x == 0) scale[row] = sc;
    uint8_t* dst = out + static_cast<int64_t>(row) * k;
    for (int i = threadIdx.x * 16; i < k; i += blockDim.x * 16) {
        const uint4 v0 = *reinterpret_cast<const uint4*>(s_row + i);
        const uint4 v1 = *reinterpret_cast<const uint4*>(s_row + i + 8);
        const __half2* h0 = reinterpret_cast<const __half2*>(&v0);
        const __half2* h1 = reinterpret_cast<const __half2*>(&v1);
        uint16_t p[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f0 = __half22float2(h0[j]);
            const float2 f1 = __half22float2(h1[j]);
            p[j] = cvt_f32x2_e4m3(f0.x * inv, f0.y * inv);
            p[4 + j] = cvt_f32x2_e4m3(f1.x * inv, f1.y * inv);
        }
        *reinterpret_cast<uint4*>(dst + i) = *reinterpret_cast<const uint4*>(p);
    }
#else
    (void)w, (void)out, (void)scale, (void)row_bytes, (void)rows, (void)k;
#endif
}

inline void launch_f16_to_fp8_rows(const __half* in, uint8_t* out, float* scale, int rows, int k, cudaStream_t st) {
    k_f16_to_fp8_rows<<<rows, 256, 0, st>>>(in, out, scale, rows, k);
}

struct DeqFp8Args {
    uint32_t type = 0;
    const uint8_t* w = nullptr;
    uint8_t* out = nullptr;
    float* scale = nullptr;
    int64_t row_bytes = 0;
    int rows = 0;
    int k = 0;
};

template <uint32_t... Ts>
inline bool launch_dequant_to_fp8_any(const DeqFp8Args& a, cudaStream_t st) {
    const size_t smem = static_cast<size_t>(a.k) * sizeof(__half);
    bool found = false;
    ((a.type == Ts ? (k_dequant_q8_to_fp8<Ts><<<a.rows, 256, smem, st>>>(a.w, a.out, a.scale, a.row_bytes, a.rows, a.k),
                      found = true)
                   : false),
     ...);
    return found;
}

inline bool launch_dequant_to_fp8(const DeqFp8Args& a, cudaStream_t st) {
    if (!fp8_dequant_k_valid(a.k)) return false;
    if (a.type == 1) {
        launch_f16_to_fp8_rows(reinterpret_cast<const __half*>(a.w), a.out, a.scale, a.rows, a.k, st);
        return true;
    }
    return launch_dequant_to_fp8_any<8, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 40, 42>(a, st);
}

}  // namespace tona::cuda
