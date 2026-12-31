// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Which conversations a stopping server writes (cache/stop_save.h) and the stop times that come from one constant.
#include <cstdio>

#include "base/stop_event.h"
#include "server/cache/disk_load.h"
#include "server/cache/stop_save.h"

using namespace tona::server;

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) std::printf("failed: %s\n", what), fails++;
}
// 100 MB written at 250 MB/s takes 0.4 s; 40000 tokens at 4000 tok/s take 10 s
StopCandidate chat(size_t tokens, double mb, double stash_s = 0.0) { return {tokens, mb * 1e6, stash_s, 0}; }
}  // namespace

int main() {
    const StopRates fast{250e6, 4000};
    // newest first; each one is cheaper to write than to compute again
    const std::vector<StopCandidate> three{chat(40000, 100), chat(30000, 100), chat(20000, 100)};
    check(choose_stop_saves(three, fast, 10).size() == 3, "all three fit in 10 s");
    // 0.4 s each: a budget of 0.9 s takes the two newest and not the third
    const auto two = choose_stop_saves(three, fast, 0.9);
    check(two.size() == 2 && two[0] == 0 && two[1] == 1, "newest first, the third does not fit");
    // a file that would not be finished is not begun, a smaller one behind it may still fit
    const std::vector<StopCandidate> mixed{chat(40000, 100), chat(30000, 1000), chat(20000, 10)};
    const auto m = choose_stop_saves(mixed, fast, 1.0);
    check(m.size() == 2 && m[0] == 0 && m[1] == 2, "a big one is skipped, a small one behind it is written");
    // a conversation that is cheaper to compute again is not written (slow disk)
    check(choose_stop_saves(three, {10e6, 4000}, 100).empty(), "slow disk: reading the chat again is cheaper");
    // the first guess replaces an unknown rate
    check(choose_stop_saves(three, {0, 4000}, 10).size() == 3, "unknown rate uses the floor rate");
    check(choose_stop_saves(three, {250e6, 0}, 10).empty(), "no prefill rate: nothing is claimed");
    // the time to get a state out of VRAM counts
    check(choose_stop_saves({chat(40000, 100, 5.0)}, fast, 4.0).empty(), "the stash time counts against the budget");
    check(choose_stop_saves({}, fast, 10).empty(), "nothing to save");
    // the budget is a fixed share of the grace; the service managers wait for the grace plus the kill wait
    check(tona::base::stop_save_budget_s() < tona::base::kServerStopGraceMs / 1000.0, "save budget is below the grace");
    check(tona::base::kServiceStopTimeoutS * 1000 == tona::base::kServerStopGraceMs + tona::base::kServerKillWaitMs,
          "service timeout is grace plus kill wait");
    // a mapped load copies some MB: it has room at 0.2 GB free RAM, below the transient floor, as at 0.6 GB above it
    // (measured copies: Ministral 0 MB, Ornith 82 MB, Inkling 492 MB)
    check(mapped_owned_budget_for(0.2e9) >= (82ull << 20), "a copy of 82 MB has room at 0.2 GB free");
    check(mapped_owned_budget_for(0.2e9) < (492ull << 20), "a copy of 492 MB has none at 0.2 GB free");
    const double above_floor = tona::backend::transient_floor_gb() * 1e9 + 0.6e9;
    check(mapped_owned_budget_for(above_floor) >= (492ull << 20), "a copy of 492 MB has room 0.6 GB above the floor");
    check(mapped_owned_budget_for(-1) == 0, "no negative room");
    return fails ? 1 : 0;
}
