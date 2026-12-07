// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Section timing of the Inkling forward pass for the speed work (TONA_INKLING_PROF=1): a hipEvent after every named
// section of a decode call; the time since the previous event is added to the section, so the launch gaps of the host
// count too. A call ends with a synchronous copy, then the events are read. The table goes to stderr at exit.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

#include "backends/hip/kernels/forward_util.h"

namespace tona::gpu::inkling {

class Prof {
public:
    Prof() : on_(std::getenv("TONA_INKLING_PROF") != nullptr) {}
    ~Prof() { dump(); }
    void dump() {
        if (!on_ || calls_.empty()) return;
        for (const auto& [kind, calls] : calls_) {
            double sum = 0;
            for (const auto& [n, ms] : total_[kind]) sum += ms;
            std::fprintf(stderr, "inkling prof: %d %s calls, %.3f ms per call\n", calls, kind.c_str(), sum / calls);
            for (const auto& [n, ms] : total_[kind])
                std::fprintf(stderr, "  %-14s %9.3f ms/call %5.1f %%\n", n.c_str(), ms / calls, 100 * ms / sum);
        }
        calls_.clear(), total_.clear();
    }
    bool on() const { return on_; }
    // kind: "decode" (one token) or "prefill" (a chunk or a verify pass); the tables are kept apart
    void begin(const char* kind) {
        if (!on_) return;
        active_ = true;
        kind_ = kind;
        names_.clear(), events_.clear();
        mark_event();
    }
    void mark(const char* name) {
        if (!active_) return;
        names_.emplace_back(name);
        mark_event();
    }
    void end() {
        if (!active_) return;
        active_ = false;
        HIPCHECK(hipEventSynchronize(events_.back()));
        for (size_t i = 0; i < names_.size(); i++) {
            float ms = 0;
            HIPCHECK(hipEventElapsedTime(&ms, events_[i], events_[i + 1]));
            total_[kind_][names_[i]] += ms;
        }
        calls_[kind_]++;
    }

private:
    void mark_event() {
        if (events_.size() >= pool_.size()) {
            pool_.emplace_back();
            HIPCHECK(hipEventCreate(&pool_.back()));
        }
        HIPCHECK(hipEventRecord(pool_[events_.size()], nullptr));
        events_.push_back(pool_[events_.size()]);
    }
    bool on_, active_ = false;
    std::string kind_;
    std::map<std::string, int> calls_;
    std::vector<hipEvent_t> pool_, events_;
    std::vector<std::string> names_;
    std::map<std::string, std::map<std::string, double>> total_;
};

}  // namespace tona::gpu::inkling
