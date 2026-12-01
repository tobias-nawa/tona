// The pass costs of the draft planning (PassCosts) derived from timed passes of a backend instead of read from a table.
// The model has a meaning for every term; its coefficients are fitted to a short sweep of passes at the start:
//   t(N tokens over K slots at the positions pos_i) =
//       L + beta N + gamma E_act(N) + w1 [every slot has one token]     fixed latency of the layers, per-token work,
//       the
//                                                                       expert weights read, the single-token kernels
//     + s (K - 1)                                                       what each further slot adds
//     + sum_i (c + a n_i) pos_i / 1000                                  the scan of each cache and what each token adds
// and the rollback of a commit that keeps m of the w verified tokens: r0 + r1 m (the state restored, the recurrence
// replayed) with E_act(N) = E (1 - (1 - k/E)^N) the distinct experts of N tokens (E experts, k used per token). Uses
// the Backend interface only; the backend must be idle and empty.
#pragma once

#include <cstdint>
#include <functional>

#include "backend/backend.h"

namespace tona::backend {

struct CalibrateOptions {
    int reps = 3;      // timed passes per point, the median counts
    int depth = 8192;  // prompt tokens of the deepest point
    int experts = 0;   // E and k of the model; 0: the expert term is linear in N
    int experts_used = 0;
    uint64_t cache_key = 0;       // not 0: the result is read from and written to the cache directory under this key
    std::function<double()> now;  // seconds; the steady clock when empty (a test injects its own)
};

// Leaves every slot it used reset and the slot that was current current again. A backend with one slot gets no `s`
// (0). Pass times are forced non-decreasing in the width.
PassCosts calibrate_pass_costs(Backend& be, uint32_t vocab, const CalibrateOptions& o = {});

}  // namespace tona::backend
