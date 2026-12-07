// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Detects the barrier stall of the expert threads on a host that takes vCPUs away, and says when to switch to fewer
// threads (backend/runtime_env.h vm_threads has the measurement). Judged on a window of at least kWindowMs: several
// calls above kSlowMs, steal above kStealFloor of all CPU time, and no major page fault. Bare metal and WSL2 see no
// steal, so they never switch; the reference path is unchanged.
//
// Why a window and not one slow call: a single call of 14.6 ms with 1 to 3 steal ticks happens once per start of the
// Coder (thread team start under KVM) and the switch it caused made the CPU-heavy passes 2 times slower (width 8:
// 75 ms against 33 ms, research/measurements/2026-11-30-cuda-coder-offload-4090.md); the stalls that the switch cures
// repeat in every layer (Bolt: 12 ms per call for hundreds of calls, steal 4 to 6 %). Why not a median: a stall from
// the first pass becomes the median and is never seen.
#pragma once
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

namespace tona::cpu {

// Steal ticks (8th field of the first line of /proc/stat); -1 when the file is missing or short (not Linux)
inline int64_t read_steal_ticks() {
    std::ifstream f("/proc/stat");
    std::string line;
    if (!std::getline(f, line)) return -1;
    std::istringstream is(line);
    std::string cpu;
    is >> cpu;
    int64_t v = 0, steal = -1;
    for (int i = 0; i < 8 && (is >> v); ++i) steal = v;
    return steal;
}

// Steal and major faults of the process since the last snapshot, and the wall time between them
struct Window {
    double ms = 0;
    int64_t steal_ticks = 0;  // USER_HZ ticks (10 ms), summed over all CPUs
    int64_t major_faults = 0;
};
struct Sample {
    int64_t steal = -1, major = 0;
};

constexpr double kWindowMs = 250.0;
constexpr double kSlowMs = 5.0;       // a call above this is a stall candidate (normal calls: 0.05 to 2 ms)
constexpr int kMinSlow = 3;           // slow calls in the window
constexpr double kStealFloor = 0.01;  // 1 % of all CPU time in the window; the stalls cured showed 4 to 6 %
constexpr double kTickMs = 10.0;

// A stall with steal and without major faults. Page faults (a model larger than RAM) stall the team the same way, but
// fewer threads do not help against them.
inline bool stall_confirmed(const Window& w, int slow_calls, int cpus) {
    if (slow_calls < kMinSlow || w.ms <= 0 || cpus <= 0 || w.steal_ticks < 0 || w.major_faults > 0) return false;
    return w.steal_ticks * kTickMs > kStealFloor * w.ms * cpus;
}

// Counts the slow calls of the current window; true when a window ended with a confirmed stall. read() returns the
// Sample (steal ticks, major faults) and is called once per window only.
class StallWindow {
public:
    template <class Read>
    bool observe(double call_ms, double now_ms, Read&& read, int cpus) {
        if (start_ < 0) {
            start_ = now_ms, base_ = read();
            return false;
        }
        if (call_ms > kSlowMs) ++slow_;
        if (now_ms - start_ < kWindowMs) return false;
        const Sample cur = read();
        const Window w{now_ms - start_, cur.steal >= 0 && base_.steal >= 0 ? cur.steal - base_.steal : -1,
                       cur.major - base_.major};
        const bool hit = stall_confirmed(w, slow_, cpus);
        start_ = now_ms, base_ = cur, slow_ = 0;
        last_ = w;
        return hit;
    }
    const Window& last() const { return last_; }

private:
    double start_ = -1;
    Sample base_;
    int slow_ = 0;
    Window last_;
};

}  // namespace tona::cpu
