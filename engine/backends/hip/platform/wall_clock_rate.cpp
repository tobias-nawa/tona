// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "backends/hip/platform/wall_clock_rate.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <thread>

#include "base/env.h"

namespace tona::gpu {

namespace {

// out[0] start tick, out[1] end tick, out[2] started, out[3] ended; stop: the host's early end
__global__ void rate_probe(volatile long long* out, const volatile int* stop, long long ticks) {
    if (threadIdx.x != 0) return;
    const long long t0 = wall_clock64();
    out[0] = t0;
    out[2] = 1;
    while (wall_clock64() - t0 < ticks && !*stop) __builtin_amdgcn_s_sleep(2);
    out[1] = wall_clock64();
    out[3] = 1;
}

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// One run: device ticks per host millisecond between the moment the host sees the start flag and the end flag; 0 on
// any failure. The kernel is bounded by its tick count and by the stop flag the host sets after 400 ms, far below
// the 2 s of the driver; the host polls with hipStreamQuery (also submits a launch that the runtime still batches)
double one_run(hipStream_t st, volatile long long* out, volatile int* stop, long long* dout, const int* dstop,
               long long ticks) {
    for (int i = 0; i < 4; i++) out[i] = 0;
    *stop = 0;
    rate_probe<<<1, 32, 0, st>>>(dout, dstop, ticks);
    (void)hipStreamQuery(st);
    const auto wait = Clock::now();
    while (out[2] == 0)
        if (ms_since(wait) > 1000) {
            *stop = 1;
            return 0.0;
        }
    const auto t0 = Clock::now();
    while (out[3] == 0) {
        if (ms_since(t0) > 400) *stop = 1;
        if (ms_since(t0) > 1500) return 0.0;
        std::this_thread::yield();
    }
    const double host_ms = ms_since(t0);
    // The end flag is seen a few microseconds after the end stamp, the start flag likewise: both are charged alike
    return host_ms > 0 ? static_cast<double>(out[1] - out[0]) / host_ms : 0.0;
}

double measure() {
    volatile long long* out = nullptr;
    volatile int* stop = nullptr;
    long long* dout = nullptr;
    int* dstop = nullptr;
    int reported = 0;
    hipStream_t st = nullptr;
    if (hipDeviceGetAttribute(&reported, hipDeviceAttributeWallClockRate, 0) != hipSuccess || reported <= 0) return 0.0;
    if (hipHostMalloc(reinterpret_cast<void**>(const_cast<long long**>(&out)), 64, hipHostMallocMapped) != hipSuccess)
        return 0.0;
    double result = 0.0;
    if (hipHostMalloc(reinterpret_cast<void**>(const_cast<int**>(&stop)), 64, hipHostMallocMapped) == hipSuccess &&
        hipHostGetDevicePointer(reinterpret_cast<void**>(&dout), const_cast<long long*>(out), 0) == hipSuccess &&
        hipHostGetDevicePointer(reinterpret_cast<void**>(&dstop), const_cast<int*>(stop), 0) == hipSuccess &&
        hipStreamCreateWithFlags(&st, hipStreamNonBlocking) == hipSuccess) {
        double v[3];
        for (double& x : v) x = one_run(st, out, stop, dout, dstop, static_cast<long long>(reported) * 20);
        if (hipStreamSynchronize(st) == hipSuccess && v[0] > 0 && v[1] > 0 && v[2] > 0) {
            std::sort(v, v + 3);
            result = v[1];
        }
    }
    if (st) (void)hipStreamDestroy(st);
    if (stop) (void)hipHostFree(const_cast<int*>(stop));
    (void)hipHostFree(const_cast<long long*>(out));
    return result;
}

}  // namespace

int wall_clock_khz() {
    static std::once_flag once;
    static int khz = 0;
    std::call_once(once, [] {
        int reported = 0;
        if (hipDeviceGetAttribute(&reported, hipDeviceAttributeWallClockRate, 0) != hipSuccess || reported <= 0) return;
        const double measured = measure();
        khz = choose_wall_khz(reported, measured);
        if (khz != reported)
            std::fprintf(stderr,
                         "wall clock: the device reports %d kHz but ticks at %d kHz (measured against the host "
                         "clock); the kernel time limits use the measured rate\n",
                         reported, khz);
        else if (tona::env::integer("TONA_WALL_CLOCK_LOG", 0) > 0)
            std::fprintf(stderr, "wall clock: reported %d kHz, measured %.0f kHz, using %d kHz\n", reported, measured,
                         khz);
    });
    return khz;
}

}  // namespace tona::gpu
