// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Diagnostic (TONA_PREFILL_STAGES=1): where the time of a prefill pass goes. Events on the compute stream split a pass
// into stages (the GPU time between two marks belongs to the later mark); the host work while the stream idles (bucket
// build) is timed on the host clock and taken out of the next GPU interval; the copy stream has its own busy time. One
// table on stderr per prefill request, from the sums over its passes.
#pragma once
#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

#include "backends/cuda/device.h"

namespace tona::cuda {

class StageTimer {
public:
    bool on() const { return on_; }

    void begin_pass(cudaStream_t st) {
        if (!on_) return;
        next_ = 0;
        marks_.clear();
        copies_.clear();
        pending_host_ms_ = 0.0;
        wall0_ = Clock::now();
        mark(st, "start");
    }

    // The GPU time since the previous mark on the compute stream belongs to `label`
    void mark(cudaStream_t st, const char* label) {
        if (!on_) return;
        cudaEvent_t e = take();
        cuda_check(cudaEventRecord(e, st), "stage mark");
        marks_.push_back({e, label, pending_host_ms_});
        pending_host_ms_ = 0.0;
    }

    // Host-only work while the stream is idle: its time is counted as `label` and taken out of the next GPU interval
    void host_span_ms(const char* label, double ms) {
        if (!on_) return;
        pending_host_ms_ += ms;
        host_[label] += ms;
    }

    void copy_begin(cudaStream_t cst) {
        if (!on_) return;
        cudaEvent_t e = take();
        cuda_check(cudaEventRecord(e, cst), "stage copy begin");
        open_ = e;
    }
    void copy_end(cudaStream_t cst) {
        if (!on_) return;
        cudaEvent_t e = take();
        cuda_check(cudaEventRecord(e, cst), "stage copy end");
        copies_.push_back({open_, e});
    }

    // After the pass: waits for the stream and adds the intervals to the sums
    void end_pass(cudaStream_t st, int n_tok) {
        if (!on_) return;
        mark(st, "end");
        cuda_check(cudaStreamSynchronize(st), "stage end sync");
        wall_ms_ += std::chrono::duration<double, std::milli>(Clock::now() - wall0_).count();
        for (size_t i = 1; i < marks_.size(); ++i) {
            float ms = 0.0f;
            cuda_check(cudaEventElapsedTime(&ms, marks_[i - 1].ev, marks_[i].ev), "stage elapsed");
            gpu_[marks_[i].label] += static_cast<double>(ms) - marks_[i].host_ms;
        }
        for (const auto& c : copies_) {
            float ms = 0.0f;
            cuda_check(cudaEventElapsedTime(&ms, c.first, c.second), "stage copy elapsed");
            copy_ms_ += ms;
        }
        ++passes_;
        tokens_ += n_tok;
    }

    void report(const char* tag) {
        if (!on_ || passes_ == 0) return;
        double gpu_sum = 0.0, host_sum = 0.0;
        for (const auto& kv : gpu_) gpu_sum += kv.second;
        for (const auto& kv : host_) host_sum += kv.second;
        std::fprintf(stderr,
                     "STAGES %s: %d passes, %lld tokens, wall %.1f ms (%.1f ms per pass), gpu stages %.1f ms, host "
                     "spans %.1f ms, sum/wall %.4f\n",
                     tag, passes_, static_cast<long long>(tokens_), wall_ms_, wall_ms_ / passes_, gpu_sum, host_sum,
                     (gpu_sum + host_sum) / wall_ms_);
        for (const auto& kv : gpu_) print_row("gpu", kv.first, kv.second);
        for (const auto& kv : host_) print_row("host", kv.first, kv.second);
        std::fprintf(stderr, "STAGES   copy stream busy (H2D, overlaps the compute stream): %.1f ms = %.1f%% of wall\n",
                     copy_ms_, 100.0 * copy_ms_ / wall_ms_);
        gpu_.clear();
        host_.clear();
        wall_ms_ = copy_ms_ = 0.0;
        passes_ = 0;
        tokens_ = 0;
    }

private:
    using Clock = std::chrono::steady_clock;
    struct Mark {
        cudaEvent_t ev;
        const char* label;
        double host_ms;
    };

    cudaEvent_t take() {
        if (next_ == pool_.size()) {
            cudaEvent_t e = nullptr;
            cuda_check(cudaEventCreate(&e), "stage event");
            pool_.push_back(e);
        }
        return pool_[next_++];
    }
    void print_row(const char* kind, const std::string& label, double ms) const {
        std::fprintf(stderr, "STAGES   %-4s %-18s %10.1f ms %6.2f%% of wall %8.2f ms per pass\n", kind, label.c_str(),
                     ms, 100.0 * ms / wall_ms_, ms / passes_);
    }

    bool on_ = std::getenv("TONA_PREFILL_STAGES") != nullptr;
    std::vector<cudaEvent_t> pool_;
    size_t next_ = 0;
    std::vector<Mark> marks_;
    std::vector<std::pair<cudaEvent_t, cudaEvent_t>> copies_;
    cudaEvent_t open_ = nullptr;
    double pending_host_ms_ = 0.0;
    Clock::time_point wall0_;
    std::map<std::string, double> gpu_, host_;
    double wall_ms_ = 0.0, copy_ms_ = 0.0;
    int passes_ = 0;
    int64_t tokens_ = 0;
};

}  // namespace tona::cuda
