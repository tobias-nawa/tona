// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "backends/cuda/host_read.h"

namespace tona::cuda {

namespace {

// The buffer is large enough that the link, not the launch, sets the time; each repetition reads all of it
constexpr size_t kBytes = size_t{128} << 20;
constexpr int kRepetitions = 4;

__global__ void read_all(const uint4* p, size_t n, unsigned* sink) {
    unsigned acc = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const uint4 v = p[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x9e3779b9u) *sink = acc;  // keeps the loads
}

double measure() {
    void* host = nullptr;
    unsigned* sink = nullptr;
    cudaEvent_t t0 = nullptr, t1 = nullptr;
    double best = 0.0;
    if (cudaHostAlloc(&host, kBytes, cudaHostAllocMapped) == cudaSuccess) {
        std::memset(host, 0x5a, kBytes);
        void* dev = nullptr;
        const size_t n = kBytes / sizeof(uint4);
        if (cudaHostGetDevicePointer(&dev, host, 0) == cudaSuccess &&
            cudaMalloc(&sink, sizeof(unsigned)) == cudaSuccess && cudaEventCreate(&t0) == cudaSuccess &&
            cudaEventCreate(&t1) == cudaSuccess) {
            read_all<<<1024, 256>>>(static_cast<const uint4*>(dev), n,
                                    sink);  // warm-up: the first launch pays the load
            for (int r = 0; r < kRepetitions && cudaDeviceSynchronize() == cudaSuccess; r++) {
                float ms = 0.0f;
                cudaEventRecord(t0);
                read_all<<<1024, 256>>>(static_cast<const uint4*>(dev), n, sink);
                cudaEventRecord(t1);
                if (cudaEventSynchronize(t1) != cudaSuccess || cudaEventElapsedTime(&ms, t0, t1) != cudaSuccess) break;
                if (ms > 0.0f) best = std::max(best, static_cast<double>(kBytes) / (ms * 1e-3));
            }
        }
    }
    if (t0) cudaEventDestroy(t0);
    if (t1) cudaEventDestroy(t1);
    if (sink) cudaFree(sink);
    if (host) cudaFreeHost(host);
    (void)cudaGetLastError();
    std::fprintf(stderr, "cuda host read: mapped memory read at %.2f GB/s (best of %d, %zu MiB)\n", best / 1e9,
                 kRepetitions, kBytes >> 20);
    return best;
}

// Best rate of copying pinned host memory to the card with the copy engine (the path of the host-expert ring)
double measure_copy() {
    void* host = nullptr;
    void* dev = nullptr;
    cudaEvent_t t0 = nullptr, t1 = nullptr;
    double best = 0.0;
    if (cudaHostAlloc(&host, kBytes, cudaHostAllocDefault) == cudaSuccess && cudaMalloc(&dev, kBytes) == cudaSuccess &&
        cudaEventCreate(&t0) == cudaSuccess && cudaEventCreate(&t1) == cudaSuccess) {
        std::memset(host, 0x5a, kBytes);
        cudaMemcpy(dev, host, kBytes, cudaMemcpyHostToDevice);  // warm-up
        for (int r = 0; r < kRepetitions; r++) {
            float ms = 0.0f;
            cudaEventRecord(t0);
            cudaMemcpyAsync(dev, host, kBytes, cudaMemcpyHostToDevice);
            cudaEventRecord(t1);
            if (cudaEventSynchronize(t1) != cudaSuccess || cudaEventElapsedTime(&ms, t0, t1) != cudaSuccess) break;
            if (ms > 0.0f) best = std::max(best, static_cast<double>(kBytes) / (ms * 1e-3));
        }
    }
    if (t0) cudaEventDestroy(t0);
    if (t1) cudaEventDestroy(t1);
    if (dev) cudaFree(dev);
    if (host) cudaFreeHost(host);
    (void)cudaGetLastError();
    std::fprintf(stderr, "cuda host read: pinned copy to the card at %.2f GB/s (best of %d, %zu MiB)\n", best / 1e9,
                 kRepetitions, kBytes >> 20);
    return best;
}

}  // namespace

double host_copy_bytes_per_s() {
    static const double rate = measure_copy();
    return rate;
}

double host_read_bytes_per_s() {
    static const double rate = measure();
    return rate;
}

}  // namespace tona::cuda
