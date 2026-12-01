// F16 tensor-core GEMM with F16 weights: y[n_tok][out_rows] = x[n_tok][k] * W[out_rows][k]^T in F32, the tile loop and
// the epilogue of kernels/ik_gemm.h, the weight tile arriving by cp.async like the activations. For the dense matrices
// of a wide pass the weights are decoded to F16 once per matrix (launch_dequant_to_f16), then every token tile reads
// them as they are: the in-kernel decoding of ik_gemm.h repeats the ALU work of the decode for every tile of tokens,
// which a matrix of thousands of tokens cannot afford (research/measurements/2026-12-01-cublaslt-replacement.md). The k
// loop is sequential, so the sum order of a row does not depend on the number of tokens.
#pragma once
#include "backend/cuda/kernels/ik_gemm.h"

namespace tona::cuda {

// Weights double buffered like the activations
template <int BM, int BN>
struct F16GemmSmem {
    __half a[2][BM * kIkGemmBk];
    __half w[2][BN * kIkGemmBk];
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// The F16 weights of rows n0.. for K columns k0..k0+63, asynchronously (rows past the matrix are zero)
template <int BN>
__device__ __forceinline__ void f16_load_w(const IkGemmArgs& a, int n0, int k0, __half* s_w) {
    for (int i = threadIdx.x; i < BN * 8; i += blockDim.x) {
        const int r = i >> 3, c = (i & 7) * 8;
        const bool valid = n0 + r < a.out_rows;
        const uint8_t* src = a.w + (valid ? (int64_t)(n0 + r) * a.row_bytes : 0) + (int64_t)(k0 + c) * 2;
        ik_h_cp16(&s_w[ik_h_swz(r, c)], src, valid);
    }
}
#endif

// grid (ceil(out_rows / BN), tasks), BN * 2 threads
template <int BM, int BN>
static __global__ void __launch_bounds__(BN * 2) k_f16_gemm(IkGemmArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if ((int)blockIdx.y >= (a.n_tasks_dev ? *a.n_tasks_dev : a.n_tasks)) return;
    constexpr int MT = IkGemmShape<BM, BN>::MT, NT = IkGemmShape<BM, BN>::NT;
    __shared__ F16GemmSmem<BM, BN> s;
    const IkGemmTask tk = ik_gemm_task(a, BM);
    const int n0 = blockIdx.x * BN;
    float acc[MT][NT][4] = {};
    const int n_chunks = a.k / kIkGemmBk;
    ik_h_load_a<BM>(a, tk, 0, s.a[0]);
    f16_load_w<BN>(a, n0, 0, s.w[0]);
    asm volatile("cp.async.commit_group;\n");
    asm volatile("cp.async.wait_all;\n");
    __syncthreads();
    for (int i = 0; i < n_chunks; ++i) {
        const int cur = i & 1, nxt = cur ^ 1;
        if (i + 1 < n_chunks) {
            ik_h_load_a<BM>(a, tk, (i + 1) * kIkGemmBk, s.a[nxt]);
            f16_load_w<BN>(a, n0, (i + 1) * kIkGemmBk, s.w[nxt]);
        }
        asm volatile("cp.async.commit_group;\n");
        ik_h_mma<BM, BN>(s.a[cur], s.w[cur], acc);
        asm volatile("cp.async.wait_all;\n");
        __syncthreads();
    }
    ik_h_store<BM, BN>(a, tk, n0, acc);
#else
    (void)a;
#endif
}

template <int BM, int BN>
inline void f16_gemm_launch(const IkGemmArgs& a, int grid_tasks, cudaStream_t s) {
    k_f16_gemm<BM, BN><<<dim3((a.out_rows + BN - 1) / BN, grid_tasks), BN * 2, 0, s>>>(a);
}

}  // namespace tona::cuda
