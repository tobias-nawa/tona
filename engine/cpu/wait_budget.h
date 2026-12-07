// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// How long the expert threads spin before they park, following the load of the machine (#100). The budget is a time in
// microseconds. A spin helps while the machine is free (no futex wake per barrier: 5 us against 30 to 250 us per call,
// research/measurements/2026-11-30-cpu-expert-call-floor-4090.md) and costs 22 to 94 % of the decode when other
// programs need the cores (research/measurements/2026-11-29-cuda-5060ti-promote-ornith-coder.md).
//
// Two signals, because a budget of 0 spins nothing and a spin gap cannot show load then:
//  - preempted: gaps of the spin loops longer than kGapUs in the call (a spinning thread that lost its core);
//  - wake_us: the longest time from the wake-up of a parked worker to the start of its work (rises when no core is
//  free).
// Down fast (halve at once), up slow (a quiet stretch of calls, one small step), and a probe that fails makes the next
// probe wait twice as long, so a steady load does not make the budget bounce between spin and park.
#pragma once
#include <algorithm>
#include <cstdint>

namespace tona::cpu {

struct CallStats {
    int preempted = 0;     // spin gaps above kGapUs counted in this call
    uint32_t wake_us = 0;  // longest wake-up latency of a parked worker in this call, 0 when none parked
};

struct WaitParams {
    uint32_t cap_us = 2000;         // largest budget
    uint32_t first_us = 25;         // first step up from parking
    uint32_t wake_calm_us = 100;    // wake-up latency at or below this is calm
    uint32_t wake_loaded_us = 500;  // above this the machine is loaded
    int preempt_limit = 2;          // spin gaps in one call that mean load
    int calm_calls = 256;           // calm calls before a step up
    int calm_calls_max = 4096;      // longest wait before a probe after failed probes
    int climb_calls = 64;           // calm calls before a step up once a spin held
    int probe_window = 32;          // calls after a step up from parking in which a load counts as a failed probe
};

class WaitController {
public:
    explicit WaitController(WaitParams p = {}) : p_(p), need_(p.calm_calls) {}

    uint32_t budget_us() const { return budget_; }
    // The last call was calm: the barriers inside a call may spin for a few microseconds
    bool calm_now() const { return last_calm_; }

    // The budget for the next call
    uint32_t on_call(const CallStats& s) {
        if (s.wake_us > 0 && (baseline_us_ == 0 || s.wake_us < baseline_us_)) baseline_us_ = s.wake_us;
        // The wake-up latency of a parked team grows with its size (about 250 us at 26 threads on a quiet host): the
        // limits scale with the lowest latency seen, so a quiet host of any size counts as calm
        const uint32_t calm_us = std::max(p_.wake_calm_us, 2 * baseline_us_ + p_.wake_calm_us / 2);
        const uint32_t loaded_us = std::max(p_.wake_loaded_us, 6 * baseline_us_);
        const bool loaded = s.preempted >= p_.preempt_limit || s.wake_us > loaded_us;
        const bool calm = s.preempted == 0 && s.wake_us <= calm_us;
        if (probe_left_ > 0) --probe_left_;
        last_calm_ = false;
        if (loaded) return lower();
        if (!calm) {
            calm_ = 0;
            return budget_;
        }
        last_calm_ = true;
        if (++calm_ >= (budget_ > 0 && probe_left_ == 0 ? std::min(need_, p_.climb_calls) : need_)) raise();
        return budget_;
    }

private:
    uint32_t lower() {
        if (budget_ == 0) {
            calm_ = 0;
            return 0;
        }
        if (probe_left_ > 0) need_ = std::min(need_ * 2, p_.calm_calls_max);  // the probe failed
        budget_ = budget_ / 2 < p_.first_us ? 0 : budget_ / 2;
        calm_ = 0;
        probe_left_ = 0;
        return budget_;
    }
    void raise() {
        calm_ = 0;
        if (budget_ == 0) {
            budget_ = std::min(p_.first_us, p_.cap_us);
            probe_left_ = p_.probe_window;
            return;
        }
        budget_ = std::min(budget_ * 2, p_.cap_us);
        if (probe_left_ == 0) need_ = p_.calm_calls;  // the spin held: probes are cheap again
    }

    WaitParams p_;
    uint32_t budget_ = 0;  // starts parked: the first calls have no signal yet
    int need_;
    int calm_ = 0;
    int probe_left_ = 0;
    bool last_calm_ = false;
    uint32_t baseline_us_ = 0;  // lowest wake-up latency seen
};

}  // namespace tona::cpu
