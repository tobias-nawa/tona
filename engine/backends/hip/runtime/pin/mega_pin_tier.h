// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The RAM governor of the pinned expert tier (docs/architecture/expert-tiers.md section 5): when other programs take
// the free RAM, whole layers of pinned experts go back to the system, the least used first, and the layers come back
// when the RAM has been free for a while. The thresholds are one formula of the free RAM that the start leaves
// (RamGovernorConfig::from_reserve). The experts of a given-back layer are read from the model file like the experts
// that never fitted the budget.
#pragma once

#include <cstdint>
#include <vector>

#include "core/memory/ram_governor.h"

namespace tona::gpu {

class Mega;

class PinTier {
public:
    // After pin_experts: the free RAM the start left is R, the pinned bytes are the budget. TONA_RAM_GOVERNOR=0 and
    // TONA_DETERMINISTIC leave the tier alone.
    void start(const Mega& m);
    // Between passes (the stream is idle, no prefill loan, no uncommitted pass) and when idle; at most every 250 ms.
    // Layers go back to the system in both; they come back only when idle: pin_layer reads about 0.5 GB from the file,
    // a pause that a running answer must not show.
    void tick(Mega& m);
    void enter_pass() { in_pass_ = true; }  // the next tick comes from a pass, not from the idle tick

private:
    int64_t give_back(Mega& m, int64_t bytes);
    bool take_back(Mega& m);
    bool on_ = false, in_pass_ = false;
    double last_s_ = -1, t0_ = 0, free_s_ = 0;  // free_s_: the time hipHostFree took in the last give-back
    int64_t budget_ = 0, reserve_ = 0;
    backend::RamGovernor gov_;
    std::vector<uint32_t> released_;  // layers given back, in release order
};

// Set the GTT room that pin_layer may still use (mega_experts.cpp)
void set_pin_gtt_left(int64_t bytes);

}  // namespace tona::gpu
