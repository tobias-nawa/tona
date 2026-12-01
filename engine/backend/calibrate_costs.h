// The pass costs of the draft planning (PassCosts) derived from timed passes of a backend instead of read from a table:
//   t(N tokens, K slots) = t0(N) + s (K - 1) + sum_i (a n_i + c) pos_i / 1000 + b (sum_i pos_i - max_i pos_i) / 1000
// t0 the single-slot pass by width at depth 0, s the time each further slot adds, a the time a token adds per 1000
// positions of its conversation, c the time a slot adds per 1000 positions (the scan of its cache, shared by its
// tokens) and b the time a further slot adds per 1000 positions on top. Uses the Backend
// interface only; the backend must be idle and empty.
#pragma once

#include <cstdint>
#include <functional>

#include "backend/backend.h"

namespace tona::backend {

struct CalibrateOptions {
    int reps = 7;                 // timed passes per point, the median counts
    int depth = 8192;             // prompt tokens of the deep points
    uint64_t cache_key = 0;       // not 0: the result is read from and written to the cache directory under this key
    std::function<double()> now;  // seconds; the steady clock when empty (a test injects its own)
};

// Leaves every slot it used reset and the slot that was current current again. A backend with one slot gets no `s`
// (0). Pass times are forced non-decreasing in the width.
PassCosts calibrate_pass_costs(Backend& be, uint32_t vocab, const CalibrateOptions& o = {});

}  // namespace tona::backend
