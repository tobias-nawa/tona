// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Small-M MoE prefill GEMM (GT = 16 tokens, GM = 64 rows, 4 simdgroups x 16 rows = 100% active SGs, only 4
// simdgroup_float8x8 accumulators, 6.4 KB TG memory). Included from gemm.metal right after gemm_body.
// Bit-identical to gemm_body (same K step GK = 32 and kk += 8 accumulation order).

template <typename E, uint NT>
static inline void gemm_load_x_n(device const float* x, constant GemmParams& P, uint k0, uint tid, GemmTg<E> m) {
    if (tid >= NT * 2u) return;
    const uint t = tid >> 1, h16 = tid & 1u;
    const int row = m.xr[t];
    threadgroup vec<E, 4>* dst = (threadgroup vec<E, 4>*)(m.xs + t * GS + (h16 << 4));
    if (row >= 0) {
        device const float4* src = (device const float4*)(x + ulong(row) * P.k + k0 + (h16 << 4));
        dst[0] = vec<E, 4>(src[0]), dst[1] = vec<E, 4>(src[1]), dst[2] = vec<E, 4>(src[2]), dst[3] = vec<E, 4>(src[3]);
    } else {
        dst[0] = vec<E, 4>(0), dst[1] = vec<E, 4>(0), dst[2] = vec<E, 4>(0), dst[3] = vec<E, 4>(0);
    }
}

template <typename T, uint NT>
static inline void gemm_body_small(device const uchar* w, device const float* x, device float* y,
                                   constant GemmParams& P, GemmTg<typename GemmElem<T>::type> m, GemmAt a) {
    using E = typename GemmElem<T>::type;
    constexpr uint NJ = NT / 8u;
    const uint mr = a.sg * 16u;
    simdgroup_float8x8 acc[2][NJ];
    for (uint i = 0; i < 2u; ++i)
        for (uint j = 0; j < NJ; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k0 = 0; k0 < P.k; k0 += GK) {
        gemm_load_w<T>(w, P, a.r0, k0, a.tid, m.ws);
        gemm_load_x_n<E, NT>(x, P, k0, a.tid, m);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < GK; kk += 8u) {
            simdgroup_matrix<E, 8, 8> wa[2], xb[NJ];
            for (uint i = 0; i < 2u; ++i) simdgroup_load(wa[i], m.ws + (mr + i * 8u) * GS + kk, GS);
            for (uint j = 0; j < NJ; ++j) simdgroup_load(xb[j], m.xs + (j * 8u) * GS + kk, GS, ulong2(0, 0), true);
            for (uint i = 0; i < 2u; ++i)
                for (uint j = 0; j < NJ; ++j) simdgroup_multiply_accumulate(acc[i][j], wa[i], xb[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 2u; ++i)
        for (uint j = 0; j < NJ; ++j)
            if (m.xr[j * 8u] >= 0) gemm_store(acc[i][j], y, P, uint2(a.r0 + mr + i * 8u, j * 8u), m, a);
}

// Separate small-M compacted MoE GEMM over glist (split = 16): avoids accumulator register union with GT = 64.
template <typename T>
kernel void gemmxg16(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                     device float* y [[buffer(2)]], device const int* off [[buffer(3)]],
                     device const int* perm [[buffer(4)]], device const int* glist [[buffer(5)]],
                     constant GemmParams& P [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    const int g = glist[tg.y];
    if (g < 0) return;
    const uint e = uint(g & 0xffff), chunk = uint(g >> 16);
    const int first = off[e] + int(chunk * 16u), n = off[e + 1] - first;
    if (n <= 0) return;
    using E = typename GemmElem<T>::type;
    threadgroup E ws[GM * GS], xs[16u * GS];
    threadgroup int xr[16u], yr[16u];
    if (tid < 16u) {
        const int s = int(tid) < n ? perm[first + int(tid)] : -1;
        xr[tid] = s >= 0 ? s / int(P.xdiv) : -1;
        yr[tid] = s;
    }
    gemm_body_small<T, 16u>(w + ulong(e) * P.ebytes, x, y, P, GemmTg<E>{ws, xs, xr, yr},
                            GemmAt{tg.x * GM, tid, sg, lane, false});
}

// clang-format off
#define GEMM_MOE16(T) \
    template [[host_name("gemmxg16_" #T)]] kernel void gemmxg16<T>(device const uchar*, device const float*, \
        device float*, device const int*, device const int*, device const int*, constant GemmParams&, uint2, uint, \
        uint, uint);
GEMM_MOE16(F32)
GEMM_MOE16(F16)
GEMM_MOE16(BF16)
GEMM_MOE16(Q80)
GEMM_MOE16(Q4K)
GEMM_MOE16(Q5K)
GEMM_MOE16(Q6K)
GEMM_MOE16(IQ4XS)
GEMM_MOE16(IQ4NL)
GEMM_MOE16(IQ2XXS)
GEMM_MOE16(IQ2XS)
GEMM_MOE16(IQ2S)
GEMM_MOE16(IQ1S)
GEMM_MOE16(IQ1M)
GEMM_MOE16(IQ3XXS)
GEMM_MOE16(IQ3XXSR)
GEMM_MOE16(IQ3S)
GEMM_MOE16(Q20)
GEMM_MOE16(NVFP4)
// clang-format on
