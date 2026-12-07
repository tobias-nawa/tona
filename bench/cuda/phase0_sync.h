// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// In-kernel sync (cooperative grid.sync, atomic barrier, host flag round-trip) and idle clock ramp.
#pragma once
#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <thread>

#include "phase0_common.h"

namespace cg = cooperative_groups;

// Hard 100 ms GPU safety cap so a spinning kernel can never hang the GPU or hit a watchdog.
constexpr uint64_t kCapNs = 100'000'000ULL;

__device__ __forceinline__ uint64_t gpu_ns() {
    uint64_t t = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__global__ void k_grid_sync(int n) {
    cg::grid_group g = cg::this_grid();
    for (int i = 0; i < n; ++i) g.sync();
}

__device__ bool atomic_grid_barrier(uint32_t* count, uint32_t* gen, uint32_t nblocks, int* err) {
    __syncthreads();
    __shared__ bool ok;
    if (threadIdx.x == 0) {
        ok = true;
        const uint32_t g0 = atomicAdd(gen, 0u);
        __threadfence();
        if (atomicAdd(count, 1u) == nblocks - 1u) {
            *count = 0u;
            __threadfence();
            atomicAdd(gen, 1u);
        } else {
            const uint64_t t0 = gpu_ns();
            while (atomicAdd(gen, 0u) == g0) {
                __nanosleep(32);
                if (gpu_ns() - t0 > kCapNs || *reinterpret_cast<volatile int*>(err) != 0) {
                    atomicExch(err, 1);
                    ok = false;
                    break;
                }
            }
        }
    }
    __syncthreads();
    return ok;
}

__global__ void k_atomic_barrier(int n, uint32_t* count, uint32_t* gen, int* err) {
    for (int i = 0; i < n; ++i) {
        if (!atomic_grid_barrier(count, gen, gridDim.x, err)) return;
    }
}

__global__ void k_block_pingpong(int n, uint32_t* flag, int* err) {
    if (threadIdx.x != 0) return;
    const uint32_t me = blockIdx.x;
    for (int i = 0; i < n; ++i) {
        const uint32_t want = 2u * i + me;
        const uint64_t t0 = gpu_ns();
        while (atomicAdd(flag, 0u) != want) {
            if (gpu_ns() - t0 > kCapNs) {
                atomicExch(err, 1);
                return;
            }
        }
        __threadfence();
        atomicExch(flag, want + 1u);
    }
}

__global__ void k_host_flag_pingpong(int n, volatile uint32_t* h2d, volatile uint32_t* d2h, int* err) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    for (int i = 1; i <= n; ++i) {
        const uint64_t t0 = gpu_ns();
        while (*h2d != (uint32_t)i) {
            if (gpu_ns() - t0 > kCapNs) {
                atomicExch_system(err, 1);
                return;
            }
        }
        __threadfence_system();
        *d2h = (uint32_t)i;
        __threadfence_system();
    }
}

__global__ void k_ramp_work(float* out, int iters) {
    uint32_t a0 = 0x38003800u, a1 = 0x38003800u, a2 = 0x38003800u, a3 = 0x38003800u;
    uint32_t b0 = 0x38003800u, b1 = 0x38003800u;
    float c[4][4] = {};
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(c[j][0]), "+f"(c[j][1]), "+f"(c[j][2]), "+f"(c[j][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
    if (c[0][0] == -1.0f) out[0] = c[0][0];
}

static void check_sync_err(int* d_err, const char* label) {
    int e = 0;
    CHECK_CUDA(cudaMemcpy(&e, d_err, sizeof(int), cudaMemcpyDeviceToHost));
    if (e != 0) {
        fprintf(stderr, "%s: hit 100 ms safety cap\n", label);
        exit(4);
    }
}

static void bench_barriers(int* d_err, uint32_t* d_count, uint32_t* d_gen) {
    const int threads = 256;
    int per_sm = 0;
    CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k_grid_sync, threads, 0));
    const int max_blocks = g_sms * per_sm;
    emit("persist", "coop max blocks per SM", per_sm, "blocks", max_blocks);

    int grids[4] = {g_sms, g_sms * 2, g_sms * 4, max_blocks};
    for (int gi = 0; gi < 4; ++gi) {
        int blocks = grids[gi];
        if (blocks > max_blocks || (gi > 0 && blocks == grids[gi - 1])) continue;
        int n = 2000;
        void* args[] = {&n};
        CHECK_CUDA(cudaLaunchCooperativeKernel((void*)k_grid_sync, dim3(blocks), dim3(threads), args, 0, nullptr));
        CHECK_CUDA(cudaDeviceSynchronize());
        for (int r = 0; r < g_reps; ++r) {
            float ms = timed_ms([&] {
                CHECK_CUDA(
                    cudaLaunchCooperativeKernel((void*)k_grid_sync, dim3(blocks), dim3(threads), args, 0, nullptr));
            });
            emit("persist", "grid.sync() (cooperative)", blocks, "us/barrier", ms * 1e3 / n);
        }
        for (int r = 0; r < g_reps; ++r) {
            CHECK_CUDA(cudaMemset(d_err, 0, 4));
            CHECK_CUDA(cudaMemset(d_count, 0, 4));
            CHECK_CUDA(cudaMemset(d_gen, 0, 4));
            void* a_args[] = {&n, &d_count, &d_gen, &d_err};
            float ms = timed_ms([&] {
                CHECK_CUDA(cudaLaunchCooperativeKernel((void*)k_atomic_barrier, dim3(blocks), dim3(threads), a_args, 0,
                                                       nullptr));
            });
            check_sync_err(d_err, "atomic_barrier");
            emit("persist", "atomic barrier (cooperative)", blocks, "us/barrier", ms * 1e3 / n);
        }
    }
}

static bool host_flag_exchange(volatile uint32_t* h2d, volatile uint32_t* d2h, int n) {
    for (int i = 1; i <= n; ++i) {
        std::atomic_thread_fence(std::memory_order_release);
        *h2d = (uint32_t)i;
        auto t0 = std::chrono::steady_clock::now();
        while (*d2h != (uint32_t)i) {
            auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0);
            if (dt.count() > 200) return false;
        }
        std::atomic_thread_fence(std::memory_order_acquire);
    }
    return true;
}

static void bench_persist() {
    int* d_err = nullptr;
    uint32_t* d_count = nullptr;
    uint32_t* d_gen = nullptr;
    uint32_t* d_flag = nullptr;
    CHECK_CUDA(cudaMalloc(&d_err, 4));
    CHECK_CUDA(cudaMalloc(&d_count, 4));
    CHECK_CUDA(cudaMalloc(&d_gen, 4));
    CHECK_CUDA(cudaMalloc(&d_flag, 4));

    bench_barriers(d_err, d_count, d_gen);

    const int pp_n = 20000;
    for (int r = 0; r < g_reps; ++r) {
        CHECK_CUDA(cudaMemset(d_err, 0, 4));
        CHECK_CUDA(cudaMemset(d_flag, 0, 4));
        float ms = timed_ms([&] { k_block_pingpong<<<2, 32>>>(pp_n, d_flag, d_err); });
        check_sync_err(d_err, "block_pingpong");
        emit("persist", "block to block (half round trip)", 2, "us", ms * 1e3 / (2.0 * pp_n));
    }

    uint32_t* h2d = nullptr;
    uint32_t* d2h = nullptr;
    int* h_err = nullptr;
    CHECK_CUDA(cudaHostAlloc(&h2d, 64, cudaHostAllocMapped));
    CHECK_CUDA(cudaHostAlloc(&d2h, 64, cudaHostAllocMapped));
    CHECK_CUDA(cudaHostAlloc(&h_err, 64, cudaHostAllocMapped));
    uint32_t* d_h2d = nullptr;
    uint32_t* d_d2h = nullptr;
    int* d_herr = nullptr;
    CHECK_CUDA(cudaHostGetDevicePointer(&d_h2d, h2d, 0));
    CHECK_CUDA(cudaHostGetDevicePointer(&d_d2h, d2h, 0));
    CHECK_CUDA(cudaHostGetDevicePointer(&d_herr, h_err, 0));

    cudaStream_t s = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    const int hn = 5000;
    for (int r = 0; r < g_reps; ++r) {
        *h2d = 0;
        *d2h = 0;
        *h_err = 0;
        k_host_flag_pingpong<<<1, 32, 0, s>>>(hn, d_h2d, d_d2h, d_herr);
        auto t0 = std::chrono::steady_clock::now();
        bool ok = host_flag_exchange(h2d, d2h, hn);
        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        CHECK_CUDA(cudaStreamSynchronize(s));
        if (!ok || *h_err != 0) {
            fprintf(stderr, "host_flag_pingpong aborted (ok=%d err=%d)\n", ok, *h_err);
            exit(4);
        }
        emit("persist", "CPU <-> GPU pinned flag (round trip)", 1, "us", us / hn);
        emit("persist", "CPU <-> GPU pinned flag (half round trip)", 1, "us", us / (2.0 * hn));
    }
    CHECK_CUDA(cudaStreamDestroy(s));
    CHECK_CUDA(cudaFreeHost(h_err));
    CHECK_CUDA(cudaFreeHost(d2h));
    CHECK_CUDA(cudaFreeHost(h2d));
    CHECK_CUDA(cudaFree(d_flag));
    CHECK_CUDA(cudaFree(d_gen));
    CHECK_CUDA(cudaFree(d_count));
    CHECK_CUDA(cudaFree(d_err));
}

static void bench_clock_ramp() {
    float* out = nullptr;
    CHECK_CUDA(cudaMalloc(&out, 4));
    cudaStream_t s = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    const int blocks = g_sms * 8;
    const int threads = 256;
    const int iters = 2000;
    const double gaps_ms[] = {0.1, 1.0, 10.0, 30.0, 100.0, 1000.0};
    const int trials = 3;
    cudaEvent_t ev[6];
    for (auto& e : ev) CHECK_CUDA(cudaEventCreate(&e));

    // Warm up once before the gap sweep.
    for (int k = 0; k < 5; ++k) k_ramp_work<<<blocks, threads, 0, s>>>(out, iters);
    CHECK_CUDA(cudaStreamSynchronize(s));

    for (double gap : gaps_ms) {
        for (int tr = 0; tr < trials; ++tr) {
            std::this_thread::sleep_for(std::chrono::microseconds((long long)(gap * 1000.0)));
            CHECK_CUDA(cudaEventRecord(ev[0], s));
            for (int k = 0; k < 5; ++k) {
                k_ramp_work<<<blocks, threads, 0, s>>>(out, iters);
                CHECK_CUDA(cudaEventRecord(ev[k + 1], s));
            }
            CHECK_CUDA(cudaStreamSynchronize(s));
            float k1 = 0.0f;
            float k5 = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&k1, ev[0], ev[1]));
            CHECK_CUDA(cudaEventElapsedTime(&k5, ev[4], ev[5]));
            emit("ramp", "k1_ms after idle", gap, "ms", k1);
            emit("ramp", "k5_ms steady", gap, "ms", k5);
        }
    }
    for (auto& e : ev) CHECK_CUDA(cudaEventDestroy(e));
    CHECK_CUDA(cudaStreamDestroy(s));
    CHECK_CUDA(cudaFree(out));
}
