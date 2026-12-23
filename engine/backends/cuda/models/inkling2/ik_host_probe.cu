// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <cuda_profiler_api.h>

#include <cstdio>
#include <cstdlib>

#include "backends/cuda/models/inkling2/ik_host_probe.h"

namespace tona::cuda {

namespace {

__global__ void k_count_host(const int* ids, int nw, int vn, int* counter) {
    int mine = 0;
    for (int i = threadIdx.x; i < nw; i += blockDim.x) mine += ids[i] >= vn;
    for (int o = 16; o > 0; o >>= 1) mine += __shfl_down_sync(0xffffffffu, mine, o);
    __shared__ int part[32];
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = mine;
    __syncthreads();
    if (threadIdx.x == 0) {
        int total = 0;
        for (int w = 0; w < (int)(blockDim.x + 31) / 32; ++w) total += part[w];
        *counter = total;
    }
}

}  // namespace

void ik_count_host_picks(const int* ids, int nw, int vram_experts, int* counter, cudaStream_t st) {
    k_count_host<<<1, 128, 0, st>>>(ids, nw, vram_experts, counter);
}

IkHostProbe::IkHostProbe() : on_(env::integer("TONA_IK_HOSTPROBE", 0) > 0) {
    if (!on_) return;
    count_.alloc(kBatch * sizeof(int));
    start_.resize(kBatch), stop_.resize(kBatch);
    for (int i = 0; i < kBatch; ++i) {
        cuda_check(cudaEventCreate(&start_[(size_t)i]), "probe event");
        cuda_check(cudaEventCreate(&stop_[(size_t)i]), "probe event");
    }
    meta_.resize(kBatch);
}

IkHostProbe::~IkHostProbe() {
    if (!on_) return;
    flush();
    print();
    for (int i = 0; i < kBatch; ++i) cudaEventDestroy(start_[(size_t)i]), cudaEventDestroy(stop_[(size_t)i]);
}

void IkHostProbe::begin(cudaStream_t st) {
    if (!on_) return;
    if (n_ == kBatch) flush();
    cuda_check(cudaEventRecord(start_[(size_t)n_], st), "probe event");
}

void IkHostProbe::end(cudaStream_t st, const int* ids, int nw, int nt, int vram_experts, size_t pick_bytes) {
    if (!on_) return;
    ik_count_host_picks(ids, nw, vram_experts, count_.as<int>() + n_, st);
    cuda_check(cudaEventRecord(stop_[(size_t)n_], st), "probe event");
    meta_[(size_t)n_++] = {nt, nw, vram_experts, pick_bytes};
}

// Reads the batch back: waits for the device, so it runs only with the probe on
void IkHostProbe::flush() {
    if (n_ == 0) return;
    cuda_check(cudaDeviceSynchronize(), "probe sync");
    std::vector<int> host((size_t)n_);
    cuda_check(cudaMemcpy(host.data(), count_.raw(), (size_t)n_ * sizeof(int), cudaMemcpyDeviceToHost), "probe copy");
    for (int i = 0; i < n_; ++i) {
        float ms = 0;
        cudaEventElapsedTime(&ms, start_[(size_t)i], stop_[(size_t)i]);
        Sums& s = sums_[meta_[(size_t)i].nt];
        const double h = host[(size_t)i];
        s.n += 1, s.h += h, s.t += ms, s.hh += h * h, s.ht += h * ms;
        s.picks += meta_[(size_t)i].nw, s.bytes += h * (double)meta_[(size_t)i].pick_bytes;
    }
    n_ = 0;
}

void IkHostProbe::print() const {
    std::fprintf(stderr, "ik host probe (expert step of a visit, after the router):\n");
    for (const auto& [nt, s] : sums_) {
        if (s.n < 2) continue;
        const double mh = s.h / s.n, mt = s.t / s.n, var = s.hh / s.n - mh * mh;
        const double slope = var > 1e-9 ? (s.ht / s.n - mh * mt) / var : 0.0;  // ms per host pick
        const double pick_mb = s.h > 0 ? s.bytes / s.h / 1e6 : 0.0;
        std::fprintf(
            stderr,
            "  width %3d: %7.0f visits, %5.2f picks, %5.2f on host (%.1f MB each), %6.3f ms per step, slope %7.4f "
            "ms per host pick = %6.2f GB/s, mean host read %6.1f MB per step = %6.2f GB/s over the step\n",
            nt, s.n, s.picks / s.n, mh, pick_mb, mt, slope, slope > 0 ? pick_mb / slope : 0.0, s.bytes / s.n / 1e6,
            mt > 0 ? s.bytes / s.n / 1e6 / mt : 0.0);
    }
}

}  // namespace tona::cuda

namespace tona::cuda {

IkProfWindow::IkProfWindow() {
    const char* v = std::getenv("TONA_IK_PROFWINDOW");
    if (v && std::sscanf(v, "%ld:%d", &first_, &passes_) != 2) first_ = -1;
    left_ = passes_;
}

void IkProfWindow::before(int nt, long pos) {
    if (first_ < 0 || open_ || left_ <= 0 || nt > 8 || pos < first_) return;
    cudaProfilerStart();
    open_ = true;
}

void IkProfWindow::after() {
    if (!open_) return;
    if (--left_ <= 0) cudaProfilerStop(), open_ = false;
}

}  // namespace tona::cuda
