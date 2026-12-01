// The pass costs of the draft planning (PassCosts) derived from timed passes of a backend instead of read from a table.
// The model has a meaning for every term; its coefficients are fitted to a short sweep of passes:
//   t(N tokens over K slots at the positions pos_i) =
//       L + beta N + gamma E_act(N) + w1 [every slot has one token]     fixed latency of the layers, per-token work,
//       the
//                                                                       expert weights read, the single-token kernels
//     + s (K - 1)                                                       what each further slot adds
//     + sum_i (c + a n_i) pos_i / 1000                                  the scan of each cache and what each token adds
// with E_act(N) = E (1 - (1 - k/E)^N) the distinct experts of N tokens (E experts, k used per token), and the rollback
// of a commit that keeps m of the w verified tokens: r0 + r1 m (the state restored, the recurrence replayed). Uses the
// Backend interface only; the backend must be idle and empty. The sweep is a list of small steps, so a server can run
// it in its idle time (CostCalibration::step) as well as at the start (calibrate_pass_costs).
#pragma once

#include <cstdint>
#include <functional>
#include <memory>

#include "backend/backend.h"

namespace tona::backend {

struct CalibrateOptions {
    int reps = 3;      // timed passes per point, the median counts
    int depth = 8192;  // prompt tokens of the deepest point
    int chunk = 128;   // prompt tokens per step: the longest a request waits for a step is about this prefill
    int experts = 0;   // E and k of the model; 0: the expert term is linear in N
    int experts_used = 0;
    double scan_prior_ms = 0;  // ms per 1000 positions and slot of reading the cache at the measured bandwidth; 0: none
    int scan_fit_depth = 16384;   // the scan term is fitted only from this depth on; below it the prior stands
    uint64_t cache_key = 0;       // not 0: calibrate_pass_costs reads and writes the cache directory under this key
    std::function<double()> now;  // seconds; the steady clock when empty (a test injects its own)
};

class CostCalibration {
public:
    CostCalibration(Backend& be, uint32_t vocab, const CalibrateOptions& o);
    ~CostCalibration();
    // One unit of work (a timed point, a part of a prompt, the fit); false once the last one is done. Each step leaves
    // the current slot as it found it
    bool step();
    bool started() const;  // a step has touched the slots
    const PassCosts& result() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

// The result of an earlier derivation under the key, or false (none, damaged, or TONA_COSTS_CACHE=0)
bool load_calibration(uint64_t key, PassCosts& c);
void store_calibration(uint64_t key, const PassCosts& c);

// All steps at once. With a cache key the result is read from the cache and written to it. Leaves every slot it used
// reset and the slot that was current current again. A backend with one slot gets no `s` (0). Pass times are forced
// non-decreasing in the width.
PassCosts calibrate_pass_costs(Backend& be, uint32_t vocab, const CalibrateOptions& o = {});

}  // namespace tona::backend
