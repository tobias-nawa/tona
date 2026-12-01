// The pass costs of the draft planning (PassCosts) derived from timed passes of a backend instead of read from a table:
// the single-slot pass by width at depth 0, the time each further slot adds to a batched pass, and the time a token
// adds per 1000 positions of its conversation. Uses the Backend interface only; the backend must be idle and empty.
#pragma once

#include <cstdint>
#include <functional>

#include "backend/backend.h"

namespace tona::backend {

struct CalibrateOptions {
    int reps = 5;                 // timed passes per point, the median counts
    int depth = 2048;             // prompt tokens of the deep point
    std::function<double()> now;  // seconds; the steady clock when empty (a test injects its own)
};

// Leaves every slot it used reset and the slot that was current current again. A backend with one slot gets no
// multi_slot (0). Pass times are forced non-decreasing in the width.
PassCosts calibrate_pass_costs(Backend& be, uint32_t vocab, const CalibrateOptions& o = {});

}  // namespace tona::backend
