// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// A team member that is late at the join barrier call after call (an efficiency core, a core held by another program)
// holds up the whole team (#100). Pure logic on the arrival times of the members, tested with injected numbers.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace tona::cpu {

struct StragglerParams {
    int64_t min_lag_ns = 100'000;  // last arrival this far behind the median counts as a late call
    int window = 64;               // calls per decision
    int confirm = 24;              // late calls in a window that make a straggler
    double same_share = 0.75;      // share of the late calls that the same member was last in
    int min_team = 4;              // never exclude below this many members
    int reprobe_calls = 8192;      // after this many calls with members excluded, all take part again
};

class StragglerDetector {
public:
    explicit StragglerDetector(int members, StragglerParams p = {})
        : p_(p), late_(static_cast<size_t>(std::max(members, 0)), 0) {
        times_.reserve(late_.size());
    }

    // arrival[i]: time member i reached the barrier (ns); active[i]: member i took part. Member 0 (the caller) is never
    // excluded. Returns the member to exclude, or -1.
    int on_call(const int64_t* arrival, const std::vector<bool>& active) {
        times_.clear();
        int last = -1;
        int64_t last_time = 0;
        const size_t limit = std::min(late_.size(), active.size());
        for (size_t i = 0; i < limit; ++i) {
            if (!active[i]) continue;
            const int64_t t = arrival[i];
            times_.push_back(t);
            if (last < 0 || t > last_time) {
                last = static_cast<int>(i);
                last_time = t;
            }
        }
        const int team = static_cast<int>(times_.size());
        if (team < 2 || last < 0) return -1;
        std::nth_element(times_.begin(), times_.begin() + team / 2, times_.end());
        if (last_time - times_[static_cast<size_t>(team / 2)] >= p_.min_lag_ns) {
            ++late_[static_cast<size_t>(last)];
            ++total_late_;
        }
        if (excluded_) ++since_exclusion_;
        if (++window_calls_ < p_.window) return -1;
        const int best = static_cast<int>(std::max_element(late_.begin(), late_.end()) - late_.begin());
        const bool found = total_late_ >= p_.confirm && best != 0 && team > p_.min_team &&
                           static_cast<double>(late_[static_cast<size_t>(best)]) >= p_.same_share * total_late_;
        clear_window();
        if (!found) return -1;
        excluded_ = true;
        since_exclusion_ = 0;
        return best;
    }

    // True when the excluded members should take part again (the cores may have changed); resets the counters
    bool reprobe() {
        if (!excluded_ || since_exclusion_ < p_.reprobe_calls) return false;
        excluded_ = false;
        since_exclusion_ = 0;
        clear_window();
        return true;
    }

private:
    void clear_window() {
        std::fill(late_.begin(), late_.end(), 0);
        total_late_ = 0;
        window_calls_ = 0;
    }

    StragglerParams p_;
    std::vector<int> late_;  // late calls per member in this window
    std::vector<int64_t> times_;
    int total_late_ = 0;
    int window_calls_ = 0;
    int since_exclusion_ = 0;
    bool excluded_ = false;
};

}  // namespace tona::cpu
