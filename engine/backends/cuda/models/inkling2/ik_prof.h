// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Per-part GPU time of the Inkling forward with CUDA events (TONA_IK_PROF=1). The rented containers give no GPU
// counters, so each part of a visit is bracketed by events on the stream; the table is printed when the forward ends.
#pragma once
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

#include "backends/cuda/device.h"
#include "base/env.h"

namespace tona::cuda {

enum IkPart {
    kPartBegin,     // pass start copies, loop messages
    kPartMix,       // depth mix of the attention inputs
    kPartCtl,       // controllers
    kPartInputs,    // copies and input norms
    kPartQkv,       // quantize and the Q, K, V, R, sink, gate matvecs
    kPartConvClip,  // K and V convolutions, clips, KV store
    kPartAttn,      // the attention kernels and the output gate
    kPartOproj,     // quantize, output projection, its convolution
    kPartResid,     // residual add, block push, FFN depth mix, controller, norm
    kPartQuantY,    // quantize of the MoE input
    kPartRoute,     // router
    kPartExperts,   // expert matvecs, SITU, quantize, combine
    kPartFfnConv,   // FFN convolution and residual
    kPartHead,      // output depth mix, norm, LM head matvec, soft cap
    kPartCopy,      // logits to the host
    // by kind of helper (TONA_IK_PROF=2): the time of every call of it, gaps before it included
    kKindCopy,
    kKindMix,
    kKindCtl,
    kKindRms,
    kKindConv,
    kKindQuant,
    kKindMv,
    kKindClip,
    kKindAttn,
    kKindMisc,
    kParts
};

class IkProf {
public:
    IkProf() : on_(env::integer("TONA_IK_PROF", 0) > 0), kinds_(env::integer("TONA_IK_PROF", 0) == 2) {
        if (!on_) return;
        events_.reserve(kMaxMarks);
        try {
            for (int i = 0; i < kMaxMarks; ++i) {
                cudaEvent_t e = nullptr;
                cuda_check(cudaEventCreate(&e), "event");
                events_.push_back(e);
            }
        } catch (...) {
            for (auto& e : events_) cudaEventDestroy(e);
            events_.clear();
            throw;
        }
    }
    ~IkProf() {
        if (!on_) return;
        print();
        for (auto& e : events_) cudaEventDestroy(e);
    }
    IkProf(const IkProf&) = delete;
    IkProf& operator=(const IkProf&) = delete;

    void suspend(bool s) { suspended_ = s; }
    void begin_step() {
        if (!on_) return;
        n_ = 0, t0_ = Clock::now();
        mark(-1);
    }
    // The part that ends here
    void mark(int part) {
        if (!on_ || suspended_ || n_ >= kMaxMarks) return;
        if (kinds_ != (part >= kKindCopy)) return;  // phase marks in mode 1, kind marks in mode 2
        parts_[n_] = part;
        cuda_check(cudaEventRecord(events_[(size_t)n_++], nullptr), "event");
    }
    void clear() { n_ = steps_ = 0, launches_ = 0, gpu_ = wall_ = queued_ = 0, std::fill(ms_, ms_ + kParts, 0.0); }
    // The host has queued the whole token (before the copy that waits for it)
    void queued() {
        if (on_) queued_ += std::chrono::duration<double, std::milli>(Clock::now() - t0_).count();
    }
    // After the last mark; the logits copy has synchronized the stream
    void end_step() {
        if (!on_) return;
        const double wall = std::chrono::duration<double, std::milli>(Clock::now() - t0_).count();
        for (int i = 1; i < n_; i++) {
            float ms = 0;
            cudaEventElapsedTime(&ms, events_[(size_t)i - 1], events_[(size_t)i]);
            ms_[parts_[i]] += ms, gpu_ += ms;
        }
        wall_ += wall, steps_++, launches_ += n_;
    }

private:
    using Clock = std::chrono::steady_clock;
    static constexpr int kMaxMarks = 32768;

    void print() const {
        static const char* names[kParts] = {
            "begin visit", "mix",          "controllers", "copies+norms", "qkv matvec", "conv+clip",    "attention",
            "o-proj",      "residual+mix", "quantize y",  "router",       "experts",    "ffn conv",     "head",
            "logits copy", "k copy",       "k depth mix", "k controller", "k rmsnorm",  "k short conv", "k quantize",
            "k matvec",    "k clips",      "k attention", "k misc"};
        if (!steps_) return;
        std::fprintf(stderr,
                     "ik prof: %d steps, %.2f ms per token wall, %.2f ms per token between events, %.2f ms until all "
                     "work is queued\n",
                     steps_, wall_ / steps_, gpu_ / steps_, queued_ / steps_);
        for (int p = 0; p < kParts; p++)
            std::fprintf(stderr, "  %-14s %7.3f ms  %5.1f %%\n", names[p], ms_[p] / steps_, 100.0 * ms_[p] / gpu_);
    }

    bool on_, kinds_, suspended_ = false;
    std::vector<cudaEvent_t> events_;
    int parts_[kMaxMarks] = {};
    int n_ = 0, steps_ = 0;
    long launches_ = 0;
    double ms_[kParts] = {}, gpu_ = 0, wall_ = 0, queued_ = 0;
    Clock::time_point t0_;
};

}  // namespace tona::cuda
