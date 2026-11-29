// Q8_0 x Q8_0 matrix product on the int8 tensor cores: out[m][n] (+)= sum over blocks of 32 of
// fma(float(int dot), scale_a[m] * scale_w[n], sum). Same arithmetic and block order as matmul_q8 (q8.h), so the result
// equals the CPU reference bit for bit. Activations a [M_pad][K] and weights w [N][K] are int8 with one F32 scale per
// block of 32 along K; M_pad is a multiple of 64 (rows >= M are read, never written), N a multiple of 64, K of 128.
#pragma once

#include "models/qwen3_embed/cuda/util.cuh"

namespace tona::qwen3_embed::cu {

constexpr int kBM = 64, kBN = 64, kBKB = 4, kBK = kBKB * 32, kSRow = kBK + 16;

struct GemmArgs {
    const int8_t *aq, *wq;
    const float *ad, *wd;
    float* out;
    int M, N, K;
    int accumulate;
};

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ void mma_s8(int* c, const uint32_t* a, const uint32_t* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

struct GemmSmem {
    int8_t a[2][kBM][kSRow], w[2][kBN][kSRow];
    float ad[2][kBM][kBKB], wd[2][kBN][kBKB];
};

// Copies the K tile kt of the block's 64 rows of A and W into stage st
__device__ __forceinline__ void gemm_load(GemmSmem& s, const GemmArgs& g, int m0, int n0, int kt, int st) {
    const int tid = threadIdx.x, nb = g.K / 32;
    for (int i = 0; i < 4; i++) {
        const int c = tid + i * 128, row = c >> 3, col = (c & 7) * 16;
        cp_async16(&s.a[st][row][col], g.aq + (size_t)(m0 + row) * g.K + kt * kBK + col);
        cp_async16(&s.w[st][row][col], g.wq + (size_t)(n0 + row) * g.K + kt * kBK + col);
    }
    if (tid < 64)
        cp_async16(&s.ad[st][tid][0], g.ad + (size_t)(m0 + tid) * nb + kt * kBKB);
    else
        cp_async16(&s.wd[st][tid - 64][0], g.wd + (size_t)(n0 + tid - 64) * nb + kt * kBKB);
}

// One block of 32 along K for the warp's 32 x 32 tile
__device__ __forceinline__ void gemm_block(const GemmSmem& s, int st, int kbi, int wm, int wn, float (&acc)[2][4][4]) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    uint32_t af[2][4], bf[4][2];
    for (int mi = 0; mi < 2; mi++) {
        const int r = wm * 32 + mi * 16 + g;
        af[mi][0] = *(const uint32_t*)&s.a[st][r][kbi * 32 + 4 * t];
        af[mi][1] = *(const uint32_t*)&s.a[st][r + 8][kbi * 32 + 4 * t];
        af[mi][2] = *(const uint32_t*)&s.a[st][r][kbi * 32 + 16 + 4 * t];
        af[mi][3] = *(const uint32_t*)&s.a[st][r + 8][kbi * 32 + 16 + 4 * t];
    }
    for (int ni = 0; ni < 4; ni++) {
        const int c = wn * 32 + ni * 8 + g;
        bf[ni][0] = *(const uint32_t*)&s.w[st][c][kbi * 32 + 4 * t];
        bf[ni][1] = *(const uint32_t*)&s.w[st][c][kbi * 32 + 16 + 4 * t];
    }
    for (int mi = 0; mi < 2; mi++) {
        const float sa0 = s.ad[st][wm * 32 + mi * 16 + g][kbi], sa1 = s.ad[st][wm * 32 + mi * 16 + g + 8][kbi];
        for (int ni = 0; ni < 4; ni++) {
            int c[4] = {0, 0, 0, 0};
            mma_s8(c, af[mi], bf[ni]);
            const float sw0 = s.wd[st][wn * 32 + ni * 8 + 2 * t][kbi], sw1 = s.wd[st][wn * 32 + ni * 8 + 2 * t + 1][kbi];
            acc[mi][ni][0] = fmaf((float)c[0], sa0 * sw0, acc[mi][ni][0]);
            acc[mi][ni][1] = fmaf((float)c[1], sa0 * sw1, acc[mi][ni][1]);
            acc[mi][ni][2] = fmaf((float)c[2], sa1 * sw0, acc[mi][ni][2]);
            acc[mi][ni][3] = fmaf((float)c[3], sa1 * sw1, acc[mi][ni][3]);
        }
    }
}

__device__ __forceinline__ void gemm_store(const GemmArgs& g, int m0, int n0, int wm, int wn, const float (&acc)[2][4][4]) {
    const int lane = threadIdx.x & 31, gr = lane >> 2, t = lane & 3;
    for (int mi = 0; mi < 2; mi++) {
        for (int ni = 0; ni < 4; ni++) {
            for (int half = 0; half < 2; half++) {
                const int r = m0 + wm * 32 + mi * 16 + gr + half * 8, c = n0 + wn * 32 + ni * 8 + 2 * t;
                if (r >= g.M) continue;
                float* o = g.out + (size_t)r * g.N + c;
                const float v0 = acc[mi][ni][half * 2], v1 = acc[mi][ni][half * 2 + 1];
                if (g.accumulate) {
                    o[0] = o[0] + v0;
                    o[1] = o[1] + v1;
                } else {
                    o[0] = v0;
                    o[1] = v1;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(128) k_gemm_q8(GemmArgs g) {
    __shared__ __align__(16) GemmSmem s;
    const int warp = threadIdx.x >> 5, wm = warp & 1, wn = warp >> 1;
    const int m0 = blockIdx.y * kBM, n0 = blockIdx.x * kBN, ntiles = g.K / kBK;
    float acc[2][4][4] = {};
    gemm_load(s, g, m0, n0, 0, 0);
    cp_commit();
    for (int kt = 0; kt < ntiles; kt++) {
        if (kt + 1 < ntiles) {
            gemm_load(s, g, m0, n0, kt + 1, (kt + 1) & 1);
            cp_commit();
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();
        for (int kbi = 0; kbi < kBKB; kbi++) gemm_block(s, kt & 1, kbi, wm, wn, acc);
        __syncthreads();
    }
    gemm_store(g, m0, n0, wm, wn, acc);
}

inline void launch_gemm(const GemmArgs& g, cudaStream_t st) {
    const dim3 grid(g.N / kBN, (g.M + kBM - 1) / kBM);
    k_gemm_q8<<<grid, 128, 0, st>>>(g);
}

}  // namespace tona::qwen3_embed::cu
