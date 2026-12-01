// Time of the GEMM calls of the batched prefill, by kind (dense matrices and experts), with CUDA events around each
// call: TONA_CUDA_GEMM_DIAG=1 prints the totals when the process ends. For the A/B of the dense kernels against the
// library (research/measurements/2026-12-01-cublaslt-replacement.md); no effect when the variable is not set.
#pragma once
#include <cuda_runtime.h>

#include <cstdio>
#include <vector>

#include "backend/env.h"

namespace tona::cuda {

class GemmDiag {
public:
    static GemmDiag& get() {
        static GemmDiag d;
        return d;
    }
    bool on() const { return on_; }
    void begin(cudaStream_t st) {
        cudaEvent_t e;
        cudaEventCreate(&e), cudaEventRecord(e, st);
        open_ = e;
    }
    void end(cudaStream_t st, bool dense) {
        cudaEvent_t e;
        cudaEventCreate(&e), cudaEventRecord(e, st);
        calls_.push_back({open_, e, dense});
    }
    ~GemmDiag() { report(); }
    // The totals so far (the engine calls it when it ends: the static of the process may outlive the CUDA context)
    void report() {
        if (!on_ || calls_.empty()) return;
        double ms[2] = {0, 0};
        long n[2] = {0, 0};
        for (const Call& c : calls_) {
            float t = 0;
            cudaEventSynchronize(c.e1);
            cudaEventElapsedTime(&t, c.e0, c.e1);
            ms[c.dense] += t, n[c.dense]++;
        }
        std::fprintf(stderr, "gemm diag: dense %ld calls %.1f ms, experts %ld calls %.1f ms\n", n[1], ms[1], n[0],
                     ms[0]);
    }

private:
    struct Call {
        cudaEvent_t e0, e1;
        bool dense;
    };
    bool on_ = env::integer("TONA_CUDA_GEMM_DIAG", 0) != 0;
    cudaEvent_t open_ = nullptr;
    std::vector<Call> calls_;
};

}  // namespace tona::cuda
