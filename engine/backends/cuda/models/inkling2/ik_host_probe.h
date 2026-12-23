// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Per visit: how many of the experts a MoE step picks sit in host memory, and how long the expert step took
// (TONA_IK_HOSTPROBE=1, with TONA_IK_GRAPH_OFF=1 because a replayed graph has no events). The rate that a pass reads
// host experts at is the slope of the step time over the host picks of the visits of one pass width; the table is
// printed when the forward ends. Counting is one kernel and two events per visit, read back in batches.
#pragma once
#include <cstddef>
#include <map>
#include <vector>

#include "backends/cuda/device.h"
#include "base/env.h"

namespace tona::cuda {

// The window of a counter profile (Nsight Compute with --profile-from-start off): TONA_IK_PROFWINDOW=<first position>:
// <passes> starts the profiler at the first narrow pass (1 to 8 tokens) whose cache already holds that many positions,
// and stops it after the given number of such passes. No effect without a profiler.
class IkProfWindow {
public:
    IkProfWindow();
    void before(int nt, long pos);  // a pass is about to launch
    void after();                   // ...and has been launched and synchronized
private:
    long first_ = -1;
    int passes_ = 0, left_ = 0;
    bool open_ = false;
};

class IkHostProbe {
public:
    IkHostProbe();
    ~IkHostProbe();
    IkHostProbe(const IkHostProbe&) = delete;
    IkHostProbe& operator=(const IkHostProbe&) = delete;

    bool on() const { return on_; }
    // The expert step of a visit starts on `st` (after the router)
    void begin(cudaStream_t st);
    // ...and ends: `ids` are the nw picked experts of the pass, those from `vram_experts` on sit in host memory, one
    // pick reads `pick_bytes` (gate and down rows of one expert)
    void end(cudaStream_t st, const int* ids, int nw, int nt, int vram_experts, size_t pick_bytes);

private:
    struct Visit {
        int nt, nw, vn;
        size_t pick_bytes;
    };
    struct Sums {  // per pass width: sums for the mean and for the least-squares slope of ms over host picks
        double n = 0, h = 0, t = 0, hh = 0, ht = 0, picks = 0, bytes = 0;
    };
    void flush();
    void print() const;

    static constexpr int kBatch = 4096;
    bool on_;
    int n_ = 0;
    std::vector<cudaEvent_t> start_, stop_;
    DevBuf count_;
    std::vector<Visit> meta_;
    std::map<int, Sums> sums_;
};

void ik_count_host_picks(const int* ids, int nw, int vram_experts, int* counter, cudaStream_t st);

}  // namespace tona::cuda
