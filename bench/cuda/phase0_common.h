// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Shared helpers for CUDA Phase 0 microbenchmarks: error checking, JSON emission, event timing.
#pragma once
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

#define CHECK_CUDA(x)                                                                             \
    do {                                                                                          \
        cudaError_t err_ = (x);                                                                   \
        if (err_ != cudaSuccess) {                                                                \
            fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(err_)); \
            exit(2);                                                                              \
        }                                                                                         \
    } while (0)

static int g_reps = 7;
static int g_sms = 0;
static int g_cc = 0;

static void emit(const char* test, const char* var, double param, const char* unit, double value) {
    printf("{\"test\":\"%s\",\"var\":\"%s\",\"param\":%.6g,\"unit\":\"%s\",\"value\":%.6g}\n", test, var, param, unit,
           value);
    fflush(stdout);
}

template <class F>
static float timed_ms(F fn, cudaStream_t stream = nullptr) {
    cudaEvent_t a = nullptr;
    cudaEvent_t b = nullptr;
    CHECK_CUDA(cudaEventCreate(&a));
    CHECK_CUDA(cudaEventCreate(&b));
    CHECK_CUDA(cudaEventRecord(a, stream));
    fn();
    CHECK_CUDA(cudaEventRecord(b, stream));
    CHECK_CUDA(cudaEventSynchronize(b));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, a, b));
    CHECK_CUDA(cudaEventDestroy(a));
    CHECK_CUDA(cudaEventDestroy(b));
    return ms;
}
