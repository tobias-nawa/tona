// Slices of one prefill, sized by time: the stall of the other conversations is the time of a slice, and the prefill
// rate falls with depth, so a fixed token count stalls them longer the deeper the prompt is. Scheduling only: the
// tokens go to the backend in the same order and in whole kernel chunks, so the chunks of a sliced run are those of a
// run in one go.
#pragma once
#include <algorithm>
#include <cstddef>

namespace tona::server {

// The wall time one slice may take: the window the others get between two slices (TONA_PREFILL_YIELD_MS), so that
// the prefill and the others share the time evenly. One constant, one knob; no extra setting for the slice.
inline constexpr double kPrefillYieldMs = 1000;

class SlicePlan {
public:
    // budget_ms: time one slice may take; granule: tokens of one kernel chunk, every slice but the last is a multiple
    // of it; fixed: tokens per slice (TONA_PREFILL_SLICE), 0 sizes them by time
    SlicePlan(double budget_ms, size_t granule, size_t fixed)
        : budget_ms_(budget_ms), granule_(std::max<size_t>(1, granule)), fixed_(fixed) {}

    // Tokens of the next slice. Before the first measurement it is one chunk: the smallest slice, which measures
    size_t next(size_t remaining) const {
        size_t k = fixed_ > 0 ? fixed_ : granule_;
        if (fixed_ == 0 && rate_ > 0)
            k = std::max(granule_, static_cast<size_t>(rate_ * budget_ms_) / granule_ * granule_);
        return std::min(k, remaining);
    }

    // A slice of `tokens` took `ms`. The rate of the latest slice is used: the depth only grows, so it is the best
    // guess for the next one
    void done(size_t tokens, double ms) {
        if (ms > 0 && tokens > 0) rate_ = static_cast<double>(tokens) / ms;
    }

    double rate_tok_per_ms() const { return rate_; }

private:
    double budget_ms_;
    size_t granule_;
    size_t fixed_;
    double rate_ = 0;
};

}  // namespace tona::server
