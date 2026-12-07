// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CUDA Phase 0 microbenchmarks: device query, VRAM/L2 bandwidth, launch/graph, PCIe, sync, compute, clock ramp.
// Build: nvcc -O3 -std=c++17 -gencode arch=compute_120a,code=sm_120a bench/cuda/phase0_micro.cu -ldl -o phase0_micro
// Run:   CUDA_VISIBLE_DEVICES=0 ./phase0_micro [vram|pcie|launch|persist|compute|ramp|all] [reps]
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "phase0_common.h"
#include "phase0_compute.h"
#include "phase0_sync.h"

__device__ __host__ inline unsigned hash32(unsigned x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

__global__ void k_fill(uint4* __restrict__ p, size_t n, unsigned seed) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        unsigned h = hash32((unsigned)i * 4u + seed);
        p[i] = make_uint4(h, hash32(h), hash32(h + 1u), hash32(h + 2u));
    }
}

__global__ void k_read(const uint4* __restrict__ p, size_t n, int passes, unsigned* out) {
    uint4 acc = {0, 0, 0, 0};
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (int k = 0; k < passes; ++k) {
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
            uint4 v = p[i];
            acc.x ^= v.x;
            acc.y += v.y;
            acc.z ^= v.z;
            acc.w += v.w;
        }
    }
    if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0x12345678u) out[0] = acc.x;
}

__global__ void k_write(uint4* __restrict__ p, size_t n, unsigned seed) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        unsigned h = (unsigned)i * 0x9e3779b9u + seed;
        p[i] = make_uint4(h, h ^ 0x5bd1e995u, h * 3u, ~h);
    }
}

__global__ void k_copy(const uint4* __restrict__ s, uint4* __restrict__ d, size_t n) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) d[i] = s[i];
}

__global__ void k_empty() {}

__global__ void k_dep_inc(uint32_t* x) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *x += 1u;
}

static int dev_attr(cudaDeviceAttr attr) {
    int v = 0;
    CHECK_CUDA(cudaDeviceGetAttribute(&v, attr, 0));
    return v;
}

static void print_device_info() {
    cudaDeviceProp p{};
    CHECK_CUDA(cudaGetDeviceProperties(&p, 0));
    g_sms = p.multiProcessorCount;
    g_cc = p.major * 10 + p.minor;
    int drv = 0;
    int rt = 0;
    CHECK_CUDA(cudaDriverGetVersion(&drv));
    CHECK_CUDA(cudaRuntimeGetVersion(&rt));
    const int clk_khz = dev_attr(cudaDevAttrClockRate);
    const int mem_khz = dev_attr(cudaDevAttrMemoryClockRate);
    const int bus_bits = dev_attr(cudaDevAttrGlobalMemoryBusWidth);
    const int l2 = dev_attr(cudaDevAttrL2CacheSize);
    const int smem_sm = dev_attr(cudaDevAttrMaxSharedMemoryPerMultiprocessor);
    const int smem_opt = dev_attr(cudaDevAttrMaxSharedMemoryPerBlockOptin);
    const int max_thr = dev_attr(cudaDevAttrMaxThreadsPerMultiProcessor);
    const int coop = dev_attr(cudaDevAttrCooperativeLaunch);
    const int timeout = dev_attr(cudaDevAttrKernelExecTimeout);
    const int host_atom = dev_attr(cudaDevAttrHostNativeAtomicSupported);
    printf(
        "{\"device\":\"%s\",\"cc\":\"%d.%d\",\"sms\":%d,\"clock_khz\":%d,\"mem_clock_khz\":%d,\"bus_bits\":%d,"
        "\"l2_bytes\":%d,\"smem_per_sm\":%d,\"smem_optin\":%d,\"max_threads_per_sm\":%d,\"coop_launch\":%d,"
        "\"exec_timeout\":%d,\"host_native_atomic\":%d,\"vram_bytes\":%zu,\"driver\":%d,\"runtime\":%d}\n",
        p.name, p.major, p.minor, g_sms, clk_khz, mem_khz, bus_bits, l2, smem_sm, smem_opt, max_thr, coop, timeout,
        host_atom, p.totalGlobalMem, drv, rt);
    fflush(stdout);
}

static void bench_vram() {
    const size_t max_bytes = 1ull << 30;
    uint4* a = nullptr;
    uint4* b = nullptr;
    unsigned* out = nullptr;
    CHECK_CUDA(cudaMalloc(&a, max_bytes));
    CHECK_CUDA(cudaMalloc(&b, max_bytes));
    CHECK_CUDA(cudaMalloc(&out, 4));

    int per_sm = 0;
    CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k_read, 256, 0));
    const int threads = 256;
    const int blocks = g_sms * per_sm;
    emit("vram", "resident blocks per SM", per_sm, "blocks", blocks);

    // Control: zeros vs random data checks for hardware memory compression artifacts.
    const size_t n1g = max_bytes / sizeof(uint4);
    CHECK_CUDA(cudaMemset(a, 0, max_bytes));
    k_read<<<blocks, threads>>>(a, n1g, 1, out);
    CHECK_CUDA(cudaDeviceSynchronize());
    for (int r = 0; r < g_reps; ++r) {
        float ms = timed_ms([&] { k_read<<<blocks, threads>>>(a, n1g, 4, out); });
        emit("vram", "read zeros (control)", 1024, "GB/s", 4.0 * max_bytes / (ms * 1e6));
    }

    k_fill<<<blocks, threads>>>(a, n1g, 1);
    k_fill<<<blocks, threads>>>(b, n1g, 2);
    CHECK_CUDA(cudaDeviceSynchronize());

    const size_t sizes_mib[] = {1, 2, 4, 8, 16, 24, 32, 48, 64, 128, 256, 1024};
    for (size_t mib : sizes_mib) {
        const size_t bytes = mib << 20;
        const size_t n = bytes / sizeof(uint4);
        const int passes = (int)std::max<size_t>(1, (4ull << 30) / bytes);
        k_read<<<blocks, threads>>>(a, n, 1, out);
        CHECK_CUDA(cudaDeviceSynchronize());
        for (int r = 0; r < g_reps; ++r) {
            float ms = timed_ms([&] { k_read<<<blocks, threads>>>(a, n, passes, out); });
            emit("vram", "read random", (double)mib, "GB/s", (double)bytes * passes / (ms * 1e6));
        }
    }

    const size_t copy_mib[] = {16, 64, 1024};
    for (size_t mib : copy_mib) {
        const size_t bytes = mib << 20;
        const size_t n = bytes / sizeof(uint4);
        const int inner = (int)std::max<size_t>(1, (4ull << 30) / bytes);
        for (int r = 0; r < g_reps; ++r) {
            float ms = timed_ms([&] {
                for (int i = 0; i < inner; ++i) k_copy<<<blocks, threads>>>(a, b, n);
            });
            emit("vram", "copy (read+write)", (double)mib, "GB/s", 2.0 * bytes * inner / (ms * 1e6));
        }
    }
    for (int r = 0; r < g_reps; ++r) {
        float ms = timed_ms([&] {
            for (int i = 0; i < 4; ++i) k_write<<<blocks, threads>>>(a, n1g, (unsigned)(r * 4 + i));
        });
        emit("vram", "write", 1024, "GB/s", 4.0 * max_bytes / (ms * 1e6));
    }
    CHECK_CUDA(cudaFree(out));
    CHECK_CUDA(cudaFree(b));
    CHECK_CUDA(cudaFree(a));
}

static void bench_graph_nodes(cudaStream_t s, uint32_t* d_cnt, int nodes, bool dependent) {
    cudaGraph_t g = nullptr;
    cudaGraphExec_t ge = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < nodes; ++i) {
        if (dependent) {
            k_dep_inc<<<1, 32, 0, s>>>(d_cnt);
        } else {
            k_empty<<<1, 32, 0, s>>>();
        }
    }
    CHECK_CUDA(cudaStreamEndCapture(s, &g));
    CHECK_CUDA(cudaGraphInstantiate(&ge, g, 0));
    CHECK_CUDA(cudaGraphLaunch(ge, s));
    CHECK_CUDA(cudaStreamSynchronize(s));
    const int reps_in = (nodes >= 1000) ? 20 : 50;
    const char* name = dependent ? "CUDA graph dependent" : "CUDA graph empty";
    for (int r = 0; r < g_reps; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps_in; ++i) CHECK_CUDA(cudaGraphLaunch(ge, s));
        CHECK_CUDA(cudaStreamSynchronize(s));
        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        emit("launch", name, nodes, "us/node", us / (reps_in * nodes));
    }
    CHECK_CUDA(cudaGraphExecDestroy(ge));
    CHECK_CUDA(cudaGraphDestroy(g));
}

static void bench_launch() {
    uint32_t* d_cnt = nullptr;
    CHECK_CUDA(cudaMalloc(&d_cnt, 4));
    CHECK_CUDA(cudaMemset(d_cnt, 0, 4));
    cudaStream_t s = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    k_empty<<<1, 32, 0, s>>>();
    CHECK_CUDA(cudaStreamSynchronize(s));

    const int n = 4000;
    for (int r = 0; r < g_reps; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n; ++i) {
            k_empty<<<1, 32, 0, s>>>();
            CHECK_CUDA(cudaStreamSynchronize(s));
        }
        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / n;
        emit("launch", "launch+sync (round trip)", 1, "us", us);

        t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n; ++i) k_empty<<<1, 32, 0, s>>>();
        CHECK_CUDA(cudaStreamSynchronize(s));
        us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / n;
        emit("launch", "back-to-back empty", 1, "us/kernel", us);

        t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n; ++i) k_dep_inc<<<1, 32, 0, s>>>(d_cnt);
        CHECK_CUDA(cudaStreamSynchronize(s));
        us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / n;
        emit("launch", "back-to-back dependent", 1, "us/kernel", us);
    }
    bench_graph_nodes(s, d_cnt, 200, false);
    bench_graph_nodes(s, d_cnt, 1000, false);
    bench_graph_nodes(s, d_cnt, 1000, true);

    CHECK_CUDA(cudaStreamDestroy(s));
    CHECK_CUDA(cudaFree(d_cnt));
}

static void bench_pcie() {
    const size_t max_bytes = 256ull << 20;
    void* pin1 = nullptr;
    void* pin2 = nullptr;
    void* dev1 = nullptr;
    void* dev2 = nullptr;
    CHECK_CUDA(cudaHostAlloc(&pin1, max_bytes, cudaHostAllocDefault));
    CHECK_CUDA(cudaHostAlloc(&pin2, max_bytes, cudaHostAllocDefault));
    CHECK_CUDA(cudaMalloc(&dev1, max_bytes));
    CHECK_CUDA(cudaMalloc(&dev2, max_bytes));
    void* page = malloc(max_bytes);
    memset(pin1, 1, max_bytes);
    memset(pin2, 2, max_bytes);
    memset(page, 3, max_bytes);

    const size_t pinned_kib[] = {64, 256, 1024, 4096, 16384, 65536, 262144};
    for (size_t kib : pinned_kib) {
        const size_t bytes = kib << 10;
        const int inner = (int)std::max<size_t>(1, (512ull << 20) / bytes);
        for (int r = 0; r < g_reps; ++r) {
            float ms = timed_ms([&] {
                for (int i = 0; i < inner; ++i) CHECK_CUDA(cudaMemcpyAsync(dev1, pin1, bytes, cudaMemcpyHostToDevice));
            });
            emit("pcie", "H2D pinned", (double)kib, "GB/s", (double)bytes * inner / (ms * 1e6));
            ms = timed_ms([&] {
                for (int i = 0; i < inner; ++i) CHECK_CUDA(cudaMemcpyAsync(pin1, dev1, bytes, cudaMemcpyDeviceToHost));
            });
            emit("pcie", "D2H pinned", (double)kib, "GB/s", (double)bytes * inner / (ms * 1e6));
        }
    }

    const size_t page_mib[] = {4, 64, 256};
    for (size_t mib : page_mib) {
        const size_t bytes = mib << 20;
        const int inner = (int)std::max<size_t>(1, (256ull << 20) / bytes);
        for (int r = 0; r < g_reps; ++r) {
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < inner; ++i) CHECK_CUDA(cudaMemcpy(dev1, page, bytes, cudaMemcpyHostToDevice));
            double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            emit("pcie", "H2D pageable", (double)(mib * 1024), "GB/s", (double)bytes * inner / s / 1e9);

            t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < inner; ++i) CHECK_CUDA(cudaMemcpy(page, dev1, bytes, cudaMemcpyDeviceToHost));
            s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            emit("pcie", "D2H pageable", (double)(mib * 1024), "GB/s", (double)bytes * inner / s / 1e9);
        }
    }

    cudaStream_t s1 = nullptr;
    cudaStream_t s2 = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
    CHECK_CUDA(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
    for (size_t mib : page_mib) {
        const size_t bytes = mib << 20;
        const int inner = (int)std::max<size_t>(1, (512ull << 20) / bytes);
        for (int r = 0; r < g_reps; ++r) {
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < inner; ++i) {
                CHECK_CUDA(cudaMemcpyAsync(dev1, pin1, bytes, cudaMemcpyHostToDevice, s1));
                CHECK_CUDA(cudaMemcpyAsync(pin2, dev2, bytes, cudaMemcpyDeviceToHost, s2));
            }
            CHECK_CUDA(cudaStreamSynchronize(s1));
            CHECK_CUDA(cudaStreamSynchronize(s2));
            double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            emit("pcie", "bidirectional pinned (sum)", (double)(mib * 1024), "GB/s", 2.0 * bytes * inner / s / 1e9);
        }
    }

    CHECK_CUDA(cudaStreamDestroy(s2));
    CHECK_CUDA(cudaStreamDestroy(s1));
    free(page);
    CHECK_CUDA(cudaFree(dev2));
    CHECK_CUDA(cudaFree(dev1));
    CHECK_CUDA(cudaFreeHost(pin2));
    CHECK_CUDA(cudaFreeHost(pin1));
}

int main(int argc, char** argv) {
    const std::string what = argc > 1 ? argv[1] : "all";
    if (argc > 2) g_reps = atoi(argv[2]);
    print_device_info();
    if (what == "vram" || what == "all") bench_vram();
    if (what == "pcie" || what == "all") bench_pcie();
    if (what == "launch" || what == "all") bench_launch();
    if (what == "persist" || what == "all") bench_persist();
    if (what == "compute" || what == "all") bench_compute();
    if (what == "ramp" || what == "all") bench_clock_ramp();
    return 0;
}
