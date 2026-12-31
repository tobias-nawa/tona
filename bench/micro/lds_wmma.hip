// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// WMMA fed from the LDS: how fast does v_wmma_f32_16x16x16_f16 run when its A operand is a ds_read_b128 per WMMA (as in
// fattn_wave.h) and how much does it gain when one LDS fragment feeds R WMMAs. Reg: operand from registers. Usage:
// lds_wmma [reps]
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

using half8 = _Float16 __attribute__((ext_vector_type(8)));
using float8 = float __attribute__((ext_vector_type(8)));

static void ck(hipError_t e, int line) {
    if (e != hipSuccess) {
        std::printf("hip error %s at line %d\n", hipGetErrorString(e), line);
        std::exit(1);
    }
}
#define CK(x) ck((x), __LINE__)

constexpr int NCH = 8, ROWS = 64, LQ = 264, ITERS = 4096;

// MODE 0: A from registers; 1: A from the LDS per WMMA; 2: A from the LDS, same address in all lanes
template <int MODE, int R, int WAVES, int STR>
__global__ void __launch_bounds__(WAVES * 32) k(float* out, const _Float16* in) {
    __shared__ __attribute__((aligned(16))) _Float16 lds[ROWS * LQ];
    for (int i = threadIdx.x; i < ROWS * LQ; i += WAVES * 32) lds[i] = in[i % 1024];
    __syncthreads();
    const int lane = threadIdx.x & 31, r16 = lane & 15, kh = (lane >> 4) * 8, w = threadIdx.x >> 5;
    half8 b[R], areg[NCH];
    for (int r = 0; r < R; r++)
        for (int j = 0; j < 8; j++) b[r][j] = in[(lane * 8 + j + r * 7) % 1024];
    for (int c = 0; c < NCH; c++)
        for (int j = 0; j < 8; j++) areg[c][j] = in[(lane * 8 + j + c * 13) % 1024];
    float8 acc[NCH] = {};
    for (int it = 0; it < ITERS; it++) {
#pragma unroll
        for (int g = 0; g < NCH / R; g++) {
            half8 a;
            if (MODE == 0)
                a = areg[g];
            else {
                const int row = (MODE == 2) ? 0 : (r16 + 16 * ((it + g + w) & 3));
                a = (MODE == 3) ? *reinterpret_cast<const half8*>(&lds[lane * 8 + 256 * ((it + g) & 7)])
                                : *reinterpret_cast<const half8*>(
                                      &lds[row * STR + 16 * ((it + g) & 1) + ((MODE == 2) ? 0 : kh)]);
            }
#pragma unroll
            for (int r = 0; r < R; r++)
                acc[g * R + r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b[r], acc[g * R + r]);
        }
    }
    float s = 0;
    for (int c = 0; c < NCH; c++)
        for (int e = 0; e < 8; e++) s += acc[c][e];
    out[blockIdx.x * WAVES * 32 + threadIdx.x] = s;
}

template <int MODE, int R, int WAVES, int STR = LQ>
void run(const char* name, float* out, const _Float16* in, int blocks, int reps) {
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0)), CK(hipEventCreate(&e1));
    std::vector<float> ms;
    for (int r = 0; r <= reps; r++) {
        CK(hipEventRecord(e0));
        k<MODE, R, WAVES, STR><<<blocks, WAVES * 32>>>(out, in);
        CK(hipEventRecord(e1)), CK(hipEventSynchronize(e1));
        float t = 0;
        CK(hipEventElapsedTime(&t, e0, e1));
        if (r > 0) ms.push_back(t);
    }
    std::sort(ms.begin(), ms.end());
    const double flop = (double)blocks * WAVES * ITERS * NCH * 8192.0;
    std::printf("%-46s waves/block %2d: %8.3f ms %7.2f TFLOPS\n", name, WAVES, ms[ms.size() / 2],
                flop / ms[ms.size() / 2] / 1e9);
    std::fflush(stdout);
}

int main(int argc, char** argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 5;
    std::vector<_Float16> h(1024);
    for (int i = 0; i < 1024; i++) h[i] = (_Float16)(((i * 37) % 17) / 64.0f - 0.1f);
    _Float16* in;
    float* out;
    CK(hipMalloc(&in, 2048)), CK(hipMalloc(&out, 1 << 22));
    CK(hipMemcpy(in, h.data(), 2048, hipMemcpyHostToDevice));
    const int blocks = 32 * 8;
    run<1, 1, 8, 264>("LDS R=1, row stride 528 B (the K reads)", out, in, blocks, reps);
    run<1, 1, 8, 40>("LDS R=1, row stride 80 B (the V^T reads)", out, in, blocks, reps);
    run<3, 1, 8>("LDS R=1, dense 16 B per lane (no row pattern)", out, in, blocks, reps);
    run<1, 1, 16, 264>("LDS R=1, row stride 528 B (the K reads)", out, in, blocks, reps);
    run<1, 1, 16, 40>("LDS R=1, row stride 80 B (the V^T reads)", out, in, blocks, reps);
    run<3, 1, 16>("LDS R=1, dense 16 B per lane (no row pattern)", out, in, blocks, reps);
    return 0;
}
