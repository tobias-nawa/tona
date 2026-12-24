// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Diagnostic (TONA_PREFILL_STAGES=1): where the time of a prefill group goes. Events on the compute stream split a
// group into stages (the GPU time between two marks belongs to the later mark); host work while the stream idles is
// timed on the host clock and taken out of the next GPU interval; the copy stream has its own busy time. One table per
// group on stderr, from the sums over its stages, in the form of the CUDA backend's table.
#pragma once
#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace tona::gpu {

class StageTimer {
public:
    bool on() const { return on_; }

    void begin_group(hipStream_t st) {
        if (!on_) return;
        next_ = 0;
        marks_.clear();
        copies_.clear();
        pending_host_ms_ = 0.0;
        wall0_ = Clock::now();
        mark(st, "start");
    }

    // The GPU time since the previous mark on the compute stream belongs to `label`
    void mark(hipStream_t st, const char* label) {
        if (!on_) return;
        hipEvent_t e = take();
        (void)hipEventRecord(e, st);
        marks_.push_back({e, label, pending_host_ms_});
        pending_host_ms_ = 0.0;
    }

    // Host work while the stream idles: counted as `label` and taken out of the next GPU interval
    void host_span_ms(const char* label, double ms) {
        if (!on_) return;
        pending_host_ms_ += ms;
        host_[label] += ms;
    }

    void copy_begin(hipStream_t cst) {
        if (!on_) return;
        hipEvent_t e = take();
        (void)hipEventRecord(e, cst);
        open_ = e;
    }
    void copy_end(hipStream_t cst) {
        if (!on_) return;
        hipEvent_t e = take();
        (void)hipEventRecord(e, cst);
        copies_.push_back({open_, e});
    }

    // After the group (the stream is synchronized): adds the intervals to the sums and prints one table
    void end_group(hipStream_t st, int64_t n_tok, const char* tag) {
        if (!on_) return;
        mark(st, "end");
        (void)hipStreamSynchronize(st);
        const double wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - wall0_).count();
        std::map<std::string, double> gpu;
        for (size_t i = 1; i < marks_.size(); ++i) {
            float ms = 0.0f;
            (void)hipEventElapsedTime(&ms, marks_[i - 1].ev, marks_[i].ev);
            gpu[marks_[i].label] += static_cast<double>(ms) - marks_[i].host_ms;
        }
        double copy_ms = 0.0, gpu_sum = 0.0, host_sum = 0.0;
        for (const auto& c : copies_) {
            float ms = 0.0f;
            (void)hipEventElapsedTime(&ms, c.first, c.second);
            copy_ms += ms;
        }
        for (const auto& kv : gpu) gpu_sum += kv.second;
        for (const auto& kv : host_) host_sum += kv.second;
        std::fprintf(stderr,
                     "STAGES %s: %lld tokens, wall %.1f ms, gpu stages %.1f ms, host spans %.1f ms, sum/wall %.4f\n",
                     tag, static_cast<long long>(n_tok), wall_ms, gpu_sum, host_sum, (gpu_sum + host_sum) / wall_ms);
        for (const auto& kv : gpu) std::fprintf(stderr, "STAGES   gpu  %-44s %10.1f ms\n", kv.first.c_str(), kv.second);
        for (const auto& kv : host_)
            std::fprintf(stderr, "STAGES   host %-44s %10.1f ms\n", kv.first.c_str(), kv.second);
        std::fprintf(stderr, "STAGES   copy stream busy (H2D, overlaps the compute stream): %.1f ms\n", copy_ms);
        host_.clear();
    }

private:
    using Clock = std::chrono::steady_clock;
    struct Mark {
        hipEvent_t ev;
        const char* label;
        double host_ms;
    };

    hipEvent_t take() {
        if (next_ == pool_.size()) {
            hipEvent_t e = nullptr;
            (void)hipEventCreate(&e);
            pool_.push_back(e);
        }
        return pool_[next_++];
    }

    bool on_ = std::getenv("TONA_PREFILL_STAGES") != nullptr;
    std::vector<hipEvent_t> pool_;
    size_t next_ = 0;
    std::vector<Mark> marks_;
    std::vector<std::pair<hipEvent_t, hipEvent_t>> copies_;
    hipEvent_t open_ = nullptr;
    double pending_host_ms_ = 0.0;
    Clock::time_point wall0_;
    std::map<std::string, double> host_;
};

// One timer for the prefill of the process (one compute thread runs a prefill at a time)
inline StageTimer& stage_timer() {
    static StageTimer t;
    return t;
}

// Host span: time of a scope on the host clock, counted as `label` when the timer is on
class HostSpan {
public:
    explicit HostSpan(const char* label) : label_(label), t0_(std::chrono::steady_clock::now()) {}
    ~HostSpan() {
        if (stage_timer().on())
            stage_timer().host_span_ms(
                label_, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_).count());
    }
    HostSpan(const HostSpan&) = delete;
    HostSpan& operator=(const HostSpan&) = delete;

private:
    const char* label_;
    std::chrono::steady_clock::time_point t0_;
};

}  // namespace tona::gpu
