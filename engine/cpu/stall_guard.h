// Detects the barrier stall of the expert threads on a host that takes vCPUs away, and says when to switch to fewer
// threads (backend/runtime_env.h vm_threads has the measurement). Both signs are needed: one call far slower than the
// running median, and steal ticks in /proc/stat since the last look. Bare metal and WSL2 see no steal, so they never
// switch; the reference path is unchanged.
#pragma once
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

namespace tona::cpu {

// Frugal running median of the call times plus the trigger test. Pure logic, no clock and no file: the unit test drives
// it.
class StallDetector {
public:
    static constexpr double kFactor =
        6.0;  // x the median: normal layers vary 2x with the token count, stalls 20 to 50x
    static constexpr double kFloorMs = 5.0;  // below this a slow call is noise, whatever the median
    static constexpr int kWarmup = 64;       // calls before the median means something

    // True when this call (ms) is a stall candidate; the median is updated either way (a stall moves it by one step)
    bool candidate(double ms) {
        const bool warm = seen_ >= kWarmup;
        const bool hit = warm && ms > kFloorMs && ms > kFactor * median_;
        if (seen_ == 0)
            median_ = ms;
        else
            median_ += (ms > median_ ? 1 : -1) * 0.02 * median_;
        ++seen_;
        return hit;
    }
    double median() const { return median_; }

private:
    double median_ = 0;
    int64_t seen_ = 0;
};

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

// Trigger rule: a stall candidate with more steal than at the last look
inline bool stall_confirmed(bool candidate, int64_t steal_now, int64_t& steal_seen) {
    const bool more = candidate && steal_now >= 0 && steal_now > steal_seen;
    if (candidate && steal_now >= 0) steal_seen = steal_now;
    return more;
}

}  // namespace tona::cpu
