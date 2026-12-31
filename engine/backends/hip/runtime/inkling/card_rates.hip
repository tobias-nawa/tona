// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdio>

#include "backends/hip/runtime/inkling/card_rates.h"

namespace tona::gpu::inkling {

namespace {

// Large enough that the link and the memory, not the launch, set the time
constexpr size_t kBytes = size_t{128} << 20;
constexpr int kRepetitions = 4;

// Best rate of `kRepetitions` runs of `copy`, with `traffic` bytes moved per run; 0 when a call fails
template <class Copy>
double best_rate(Copy copy, double traffic) {
    hipEvent_t t0 = nullptr, t1 = nullptr;
    double best = 0.0;
    if (hipEventCreate(&t0) == hipSuccess && hipEventCreate(&t1) == hipSuccess && copy() == hipSuccess &&
        hipDeviceSynchronize() == hipSuccess) {  // warm-up: the first copy pays the setup
        for (int r = 0; r < kRepetitions; r++) {
            float ms = 0.0f;
            if (hipEventRecord(t0) != hipSuccess || copy() != hipSuccess || hipEventRecord(t1) != hipSuccess ||
                hipEventSynchronize(t1) != hipSuccess || hipEventElapsedTime(&ms, t0, t1) != hipSuccess)
                break;
            if (ms > 0.0f) best = std::max(best, traffic / (ms * 1e-3));
        }
    }
    if (t0) (void)hipEventDestroy(t0);
    if (t1) (void)hipEventDestroy(t1);
    return best;
}

CardRates measure() {
    CardRates r;
    void *host = nullptr, *a = nullptr, *b = nullptr;
    if (hipHostMalloc(&host, kBytes, hipHostMallocDefault) == hipSuccess && hipMalloc(&a, kBytes) == hipSuccess &&
        hipMalloc(&b, kBytes) == hipSuccess) {
        r.host_bytes_per_s =
            best_rate([&] { return hipMemcpy(a, host, kBytes, hipMemcpyHostToDevice); }, double(kBytes));
        r.device_bytes_per_s =
            best_rate([&] { return hipMemcpy(b, a, kBytes, hipMemcpyDeviceToDevice); }, 2.0 * double(kBytes));
    }
    if (host) (void)hipHostFree(host);
    if (a) (void)hipFree(a);
    if (b) (void)hipFree(b);
    (void)hipGetLastError();
    std::fprintf(stderr,
                 "hip card rates: memory %.1f GB/s (copy inside the card), host link %.1f GB/s (best of %d, %zu MiB)\n",
                 r.device_bytes_per_s / 1e9, r.host_bytes_per_s / 1e9, kRepetitions, kBytes >> 20);
    return r;
}

}  // namespace

const CardRates& card_rates() {
    static const CardRates rates = measure();
    return rates;
}

}  // namespace tona::gpu::inkling
