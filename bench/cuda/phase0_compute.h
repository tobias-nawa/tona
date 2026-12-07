// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Compute peak microbenchmarks: vector FMA, PTX mma.sync (f16, bf16, int8, int4, fp8, fp4), cuBLASLt GEMM.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <library_types.h>

#include <chrono>
#include <cstdint>
#include <cstdio>

#include "phase0_common.h"

constexpr int kMmaAcc = 4;
constexpr int kMmaIter = 8192;

__global__ void k_fma_f32(float* out, int seed) {
    float x[8];
    for (int j = 0; j < 8; ++j) x[j] = (float)(threadIdx.x + j + seed) * 1e-3f;
    const float m = 0.9991f;
    const float k = 1e-4f;
    for (int it = 0; it < kMmaIter * 4; ++it) {
#pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = fmaf(x[j], m, k);
    }
    float s = 0.0f;
    for (int j = 0; j < 8; ++j) s += x[j];
    if (s == -1.0f) out[0] = s;
}

__global__ void k_mma_f16_f32(float* out, int seed) {
    uint32_t a0 = 0x38003800u + seed, a1 = 0x38003800u, a2 = 0x38003800u, a3 = 0x38003800u;
    uint32_t b0 = 0x38003800u - seed, b1 = 0x38003800u;
    float c[kMmaAcc][4] = {};
    for (int it = 0; it < kMmaIter; ++it) {
#pragma unroll
        for (int j = 0; j < kMmaAcc; ++j) {
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(c[j][0]), "+f"(c[j][1]), "+f"(c[j][2]), "+f"(c[j][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
    float s = c[0][0] + c[1][1] + c[2][2] + c[3][3];
    if (s == -1.0f) out[0] = s;
}

__global__ void k_mma_f16_f16(float* out, int seed) {
    uint32_t a0 = 0x38003800u + seed, a1 = 0x38003800u, a2 = 0x38003800u, a3 = 0x38003800u;
    uint32_t b0 = 0x38003800u - seed, b1 = 0x38003800u;
    uint32_t c[kMmaAcc][2] = {};
    for (int it = 0; it < kMmaIter; ++it) {
#pragma unroll
        for (int j = 0; j < kMmaAcc; ++j) {
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                : "+r"(c[j][0]), "+r"(c[j][1])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
    if ((c[0][0] ^ c[1][1] ^ c[2][0] ^ c[3][1]) == 0xdeadbeefu) out[0] = 1.0f;
}

__global__ void k_mma_bf16_f32(float* out, int seed) {
    uint32_t a0 = 0x3f003f00u + seed, a1 = 0x3f003f00u, a2 = 0x3f003f00u, a3 = 0x3f003f00u;
    uint32_t b0 = 0x3f003f00u - seed, b1 = 0x3f003f00u;
    float c[kMmaAcc][4] = {};
    for (int it = 0; it < kMmaIter; ++it) {
#pragma unroll
        for (int j = 0; j < kMmaAcc; ++j) {
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(c[j][0]), "+f"(c[j][1]), "+f"(c[j][2]), "+f"(c[j][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
    float s = c[0][0] + c[1][1] + c[2][2] + c[3][3];
    if (s == -1.0f) out[0] = s;
}

__global__ void k_mma_int8_i32(float* out, int seed) {
    uint32_t a0 = 0x01010101u + seed, a1 = 0x01010101u, a2 = 0x01010101u, a3 = 0x01010101u;
    uint32_t b0 = 0x01010101u - seed, b1 = 0x01010101u;
    int32_t c[kMmaAcc][4] = {};
    for (int it = 0; it < kMmaIter; ++it) {
#pragma unroll
        for (int j = 0; j < kMmaAcc; ++j) {
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+r"(c[j][0]), "+r"(c[j][1]), "+r"(c[j][2]), "+r"(c[j][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
    int32_t s = c[0][0] ^ c[1][1] ^ c[2][2] ^ c[3][3];
    if (s == 0x12345678) out[0] = (float)s;
}

__global__ void k_mma_int4_i32(float* out, int seed) {
    uint32_t a0 = 0x11111111u + seed, a1 = 0x11111111u, a2 = 0x11111111u, a3 = 0x11111111u;
    uint32_t b0 = 0x11111111u - seed, b1 = 0x11111111u;
    int32_t c[kMmaAcc][4] = {};
    for (int it = 0; it < kMmaIter; ++it) {
#pragma unroll
        for (int j = 0; j < kMmaAcc; ++j) {
            asm volatile(
                "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+r"(c[j][0]), "+r"(c[j][1]), "+r"(c[j][2]), "+r"(c[j][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
    int32_t s = c[0][0] ^ c[1][1] ^ c[2][2] ^ c[3][3];
    if (s == 0x12345678) out[0] = (float)s;
}

__global__ void k_mma_fp8_f32(float* out, int seed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t a0 = 0x38383838u + seed, a1 = 0x38383838u, a2 = 0x38383838u, a3 = 0x38383838u;
    uint32_t b0 = 0x38383838u - seed, b1 = 0x38383838u;
    float c[kMmaAcc][4] = {};
    for (int it = 0; it < kMmaIter; ++it) {
#pragma unroll
        for (int j = 0; j < kMmaAcc; ++j) {
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(c[j][0]), "+f"(c[j][1]), "+f"(c[j][2]), "+f"(c[j][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
    float s = c[0][0] + c[1][1] + c[2][2] + c[3][3];
    if (s == -1.0f) out[0] = s;
#else
    if (seed == -999) out[0] = 0.0f;
#endif
}

__global__ void k_mma_fp8_f16(float* out, int seed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t a0 = 0x38383838u + seed, a1 = 0x38383838u, a2 = 0x38383838u, a3 = 0x38383838u;
    uint32_t b0 = 0x38383838u - seed, b1 = 0x38383838u;
    uint32_t c[kMmaAcc][2] = {};
    for (int it = 0; it < kMmaIter; ++it) {
#pragma unroll
        for (int j = 0; j < kMmaAcc; ++j) {
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                : "+r"(c[j][0]), "+r"(c[j][1])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
    if ((c[0][0] ^ c[1][1] ^ c[2][0] ^ c[3][1]) == 0xdeadbeefu) out[0] = 1.0f;
#else
    if (seed == -999) out[0] = 0.0f;
#endif
}

__global__ void k_mma_fp4_f32(float* out, int seed) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    uint32_t a0 = 0x22222222u + seed, a1 = 0x22222222u, a2 = 0x22222222u, a3 = 0x22222222u;
    uint32_t b0 = 0x22222222u - seed, b1 = 0x22222222u;
    uint32_t sa = 0x7f7f7f7fu;
    uint32_t sb = 0x7f7f7f7fu;
    float c[kMmaAcc][4] = {};
    for (int it = 0; it < kMmaIter; ++it) {
#pragma unroll
        for (int j = 0; j < kMmaAcc; ++j) {
            asm volatile(
                "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
                : "+f"(c[j][0]), "+f"(c[j][1]), "+f"(c[j][2]), "+f"(c[j][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
        }
    }
    float s = c[0][0] + c[1][1] + c[2][2] + c[3][3];
    if (s == -1.0f) out[0] = s;
#else
    if (seed == -999) out[0] = 0.0f;
#endif
}

static void run_ptx_peak(const char* name, void (*kern)(float*, int), double flop_per_warp_op, double ops_per_warp,
                         const char* unit) {
    float* out = nullptr;
    CHECK_CUDA(cudaMalloc(&out, 4));
    const int threads = 256;
    const int blocks = g_sms * 16;
    const int launches = 4;
    auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 0.5) {
        kern<<<blocks, threads>>>(out, 1);
        CHECK_CUDA(cudaDeviceSynchronize());
    }
    const double warps = (double)blocks * threads / 32.0;
    for (int r = 0; r < g_reps; ++r) {
        float ms = timed_ms([&] {
            for (int i = 0; i < launches; ++i) kern<<<blocks, threads>>>(out, r + i);
        });
        emit("peak", name, 0, unit, launches * warps * ops_per_warp * flop_per_warp_op / (ms * 1e9));
    }
    CHECK_CUDA(cudaFree(out));
}

// Dynamic cuBLASLt loader so phase0_micro builds on CUDA runtime containers without cublasLt-dev headers.
struct LtAlgo {
    uint64_t data[8];
};
struct LtHeuristic {
    LtAlgo algo;
    size_t workspace_size;
    int state;
    float waves_count;
    int reserved[4];
};
struct LtApi {
    void* lib = nullptr;
    int (*create)(void**) = nullptr;
    int (*destroy)(void*) = nullptr;
    int (*desc_create)(void**, int, cudaDataType_t) = nullptr;
    int (*desc_destroy)(void*) = nullptr;
    int (*desc_set)(void*, int, const void*, size_t) = nullptr;
    int (*layout_create)(void**, cudaDataType_t, uint64_t, uint64_t, int64_t) = nullptr;
    int (*layout_destroy)(void*) = nullptr;
    int (*pref_create)(void**) = nullptr;
    int (*pref_destroy)(void*) = nullptr;
    int (*pref_set)(void*, int, const void*, size_t) = nullptr;
    int (*get_heur)(void*, void*, void*, void*, void*, void*, void*, int, LtHeuristic*, int*) = nullptr;
    int (*matmul)(void*, void*, const void*, const void*, void*, const void*, void*, const void*, const void*, void*,
                  void*, void*, const LtAlgo*, void*, size_t, cudaStream_t) = nullptr;
};

static bool load_cublaslt(LtApi& api) {
    const char* libs[] = {"libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"};
    for (const char* p : libs) {
        api.lib = dlopen(p, RTLD_LAZY);
        if (api.lib) break;
    }
    if (!api.lib) return false;
    api.create = (decltype(api.create))dlsym(api.lib, "cublasLtCreate");
    api.destroy = (decltype(api.destroy))dlsym(api.lib, "cublasLtDestroy");
    api.desc_create = (decltype(api.desc_create))dlsym(api.lib, "cublasLtMatmulDescCreate");
    api.desc_destroy = (decltype(api.desc_destroy))dlsym(api.lib, "cublasLtMatmulDescDestroy");
    api.desc_set = (decltype(api.desc_set))dlsym(api.lib, "cublasLtMatmulDescSetAttribute");
    api.layout_create = (decltype(api.layout_create))dlsym(api.lib, "cublasLtMatrixLayoutCreate");
    api.layout_destroy = (decltype(api.layout_destroy))dlsym(api.lib, "cublasLtMatrixLayoutDestroy");
    api.pref_create = (decltype(api.pref_create))dlsym(api.lib, "cublasLtMatmulPreferenceCreate");
    api.pref_destroy = (decltype(api.pref_destroy))dlsym(api.lib, "cublasLtMatmulPreferenceDestroy");
    api.pref_set = (decltype(api.pref_set))dlsym(api.lib, "cublasLtMatmulPreferenceSetAttribute");
    api.get_heur = (decltype(api.get_heur))dlsym(api.lib, "cublasLtMatmulAlgoGetHeuristic");
    api.matmul = (decltype(api.matmul))dlsym(api.lib, "cublasLtMatmul");
    return api.create && api.matmul && api.get_heur;
}

struct LtGemmSpec {
    const char* name;
    const char* unit;
    cudaDataType_t a_type;
    cudaDataType_t c_type;
    int comp;
    cudaDataType_t scale_type;
    int n;
    bool tn_layout;
};

static void run_lt_gemm(const LtApi& api, void* lt, const LtGemmSpec& sp, void* ws) {
    const size_t ws_bytes = 32ull << 20;
    const size_t ea = (sp.a_type == CUDA_R_32F) ? 4 : (sp.a_type == CUDA_R_16F || sp.a_type == CUDA_R_16BF) ? 2 : 1;
    const size_t ec = (sp.c_type == CUDA_R_32F || sp.c_type == CUDA_R_32I) ? 4 : 2;
    void* da = nullptr;
    void* db = nullptr;
    void* dc = nullptr;
    const size_t cnt = (size_t)sp.n * sp.n;
    CHECK_CUDA(cudaMalloc(&da, cnt * ea));
    CHECK_CUDA(cudaMalloc(&db, cnt * ea));
    CHECK_CUDA(cudaMalloc(&dc, cnt * ec));
    CHECK_CUDA(cudaMemset(da, 0x11, cnt * ea));
    CHECK_CUDA(cudaMemset(db, 0x11, cnt * ea));
    CHECK_CUDA(cudaMemset(dc, 0, cnt * ec));

    void* desc = nullptr;
    void* la = nullptr;
    void* lb = nullptr;
    void* lc = nullptr;
    void* pref = nullptr;
    api.desc_create(&desc, sp.comp, sp.scale_type);
    int op_a = sp.tn_layout ? 1 : 0;
    int op_b = 0;
    api.desc_set(desc, 3, &op_a, sizeof(op_a));
    api.desc_set(desc, 4, &op_b, sizeof(op_b));
    api.layout_create(&la, sp.a_type, sp.n, sp.n, sp.n);
    api.layout_create(&lb, sp.a_type, sp.n, sp.n, sp.n);
    api.layout_create(&lc, sp.c_type, sp.n, sp.n, sp.n);
    api.pref_create(&pref);
    api.pref_set(pref, 1, &ws_bytes, sizeof(ws_bytes));

    LtHeuristic heur{};
    int found = 0;
    if (api.get_heur(lt, desc, la, lb, lc, lc, pref, 1, &heur, &found) == 0 && found > 0) {
        alignas(16) uint8_t alpha[16] = {};
        alignas(16) uint8_t beta[16] = {};
        if (sp.scale_type == CUDA_R_32F) {
            *(float*)alpha = 1.0f;
        } else if (sp.scale_type == CUDA_R_16F) {
            *(__half*)alpha = __float2half(1.0f);
        } else {
            *(int32_t*)alpha = 1;
        }
        auto invoke = [&] {
            api.matmul(lt, desc, alpha, da, la, db, lb, beta, dc, lc, dc, lc, &heur.algo, ws, ws_bytes, nullptr);
        };
        auto t0 = std::chrono::steady_clock::now();
        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 0.4) {
            invoke();
            CHECK_CUDA(cudaDeviceSynchronize());
        }
        for (int r = 0; r < g_reps; ++r) {
            float ms = timed_ms([&] {
                for (int i = 0; i < 4; ++i) invoke();
            });
            emit("cublaslt", sp.name, sp.n, sp.unit, 8.0 * sp.n * sp.n * sp.n / (ms * 1e9));
        }
    } else {
        fprintf(stderr, "cublasLt unavailable for %s\n", sp.name);
    }

    api.pref_destroy(pref);
    api.layout_destroy(lc);
    api.layout_destroy(lb);
    api.layout_destroy(la);
    api.desc_destroy(desc);
    CHECK_CUDA(cudaFree(dc));
    CHECK_CUDA(cudaFree(db));
    CHECK_CUDA(cudaFree(da));
}

static void bench_compute() {
    const double mma_ops = (double)kMmaIter * kMmaAcc;
    run_ptx_peak("FMA f32 (vector)", k_fma_f32, 2.0 * 32.0, (double)kMmaIter * 4.0 * 8.0, "TFLOPS");
    run_ptx_peak("MMA f16 -> f32", k_mma_f16_f32, 2.0 * 16 * 8 * 16, mma_ops, "TFLOPS");
    run_ptx_peak("MMA f16 -> f16", k_mma_f16_f16, 2.0 * 16 * 8 * 16, mma_ops, "TFLOPS");
    run_ptx_peak("MMA bf16 -> f32", k_mma_bf16_f32, 2.0 * 16 * 8 * 16, mma_ops, "TFLOPS");
    run_ptx_peak("MMA int8 -> i32", k_mma_int8_i32, 2.0 * 16 * 8 * 32, mma_ops, "TOPS");
    run_ptx_peak("MMA int4 -> i32", k_mma_int4_i32, 2.0 * 16 * 8 * 64, mma_ops, "TOPS");
    if (g_cc >= 89) {
        run_ptx_peak("MMA fp8 e4m3 -> f32", k_mma_fp8_f32, 2.0 * 16 * 8 * 32, mma_ops, "TFLOPS");
        run_ptx_peak("MMA fp8 e4m3 -> f16", k_mma_fp8_f16, 2.0 * 16 * 8 * 32, mma_ops, "TFLOPS");
    }
    if (g_cc >= 120) {
        run_ptx_peak("MMA mxf4 fp4 -> f32", k_mma_fp4_f32, 2.0 * 16 * 8 * 64, mma_ops, "TFLOPS");
    }

    LtApi api{};
    if (!load_cublaslt(api)) {
        fprintf(stderr, "libcublasLt not found; skipping cuBLASLt GEMMs\n");
        return;
    }
    void* lt = nullptr;
    api.create(&lt);
    void* ws = nullptr;
    CHECK_CUDA(cudaMalloc(&ws, 32ull << 20));
    const int n = 4096;
    const LtGemmSpec specs[] = {
        {"cuBLASLt f32", "TFLOPS", CUDA_R_32F, CUDA_R_32F, 68, CUDA_R_32F, n, false},
        {"cuBLASLt tf32", "TFLOPS", CUDA_R_32F, CUDA_R_32F, 77, CUDA_R_32F, n, false},
        {"cuBLASLt f16 -> f32", "TFLOPS", CUDA_R_16F, CUDA_R_16F, 68, CUDA_R_32F, n, true},
        {"cuBLASLt f16 -> f16", "TFLOPS", CUDA_R_16F, CUDA_R_16F, 64, CUDA_R_16F, n, true},
        {"cuBLASLt bf16 -> f32", "TFLOPS", CUDA_R_16BF, CUDA_R_16BF, 68, CUDA_R_32F, n, true},
        {"cuBLASLt int8 -> i32", "TOPS", CUDA_R_8I, CUDA_R_32I, 70, CUDA_R_32I, n, true},
        {"cuBLASLt fp8 e4m3 -> f32", "TFLOPS", CUDA_R_8F_E4M3, CUDA_R_16BF, 68, CUDA_R_32F, n, true},
    };
    for (const auto& sp : specs) run_lt_gemm(api, lt, sp, ws);
    CHECK_CUDA(cudaFree(ws));
    api.destroy(lt);
    dlclose(api.lib);
}
