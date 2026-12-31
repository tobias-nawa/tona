// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// How long a conversation may run before another one of the same role takes its slot (backends with one slot take
// turns by parking). A switch (park one conversation, resume the other) costs time that produces no token; the turn is
// the shortest one for which that cost stays below a fixed share of the time, measured while the server runs:
//   turn = switch_seconds * (1 - share) / share
// The share and the lower limit follow the priority (work switches most often, tona least). Before the first switch
// was measured the turn is the fixed value of the priority. Pure logic, unit-tested with fake numbers.
#pragma once

#include <algorithm>
#include <cstdint>

#include "core/memory/priority.h"

namespace tona::server {

// A conversation is never parked before it produced this many tokens in its turn: a tool call or a short answer ends in
// one turn instead of being cut in two with a switch in between. About one paragraph or one tool call.
inline constexpr int64_t kShortAnswerTokens = 128;

struct TurnPolicy {
    double share = 0.10;      // allowed share of the time that goes into switching
    double floor_s = 1.0;     // shortest turn
    double fallback_s = 5.0;  // before a switch was measured: the fixed quantum of the priority
};

inline constexpr double kTurnCeilingS = 60.0;  // a conversation that waits longer looks stuck

// Work: 20%, floor one fifth of the old quantum (0.4 s); balanced: 10%, 1 s; tona: 5%, 2 s. The order of the old fixed
// quanta (2 s, 5 s, 10 s) stays for every switch time.
inline TurnPolicy turn_policy(backend::Priority p) {
    const double old_s = static_cast<double>(backend::priority_policy(p).preempt_quantum_ms) / 1000.0;
    switch (p) {
        case backend::Priority::Work:
            return {0.20, old_s / 5.0, old_s};
        case backend::Priority::Tona:
            return {0.05, old_s / 5.0, old_s};
        case backend::Priority::Balanced:
            break;
    }
    return {0.10, old_s / 5.0, old_s};
}

// Time of the last switches: park of the conversation that leaves and resume of the one that comes, each a moving
// average (the next switch is likely about as big as the recent ones).
class SwitchMeter {
public:
    void observe_park(double seconds) { fold(park_, seconds); }
    void observe_resume(double seconds) { fold(resume_, seconds); }
    bool known() const { return park_ > 0.0 || resume_ > 0.0; }
    // Park and resume; the one that was not seen yet counts like the other
    double switch_seconds() const {
        if (!known()) return 0.0;
        return (park_ > 0.0 ? park_ : resume_) + (resume_ > 0.0 ? resume_ : park_);
    }

private:
    static void fold(double& avg, double s) {
        if (s <= 0.0) return;
        avg = avg > 0.0 ? 0.5 * avg + 0.5 * s : s;
    }
    double park_ = 0.0, resume_ = 0.0;
};

inline double turn_seconds(const TurnPolicy& pol, const SwitchMeter& m) {
    if (!m.known()) return pol.fallback_s;
    const double want = m.switch_seconds() * (1.0 - pol.share) / pol.share;
    return std::clamp(want, pol.floor_s, kTurnCeilingS);
}

}  // namespace tona::server
