// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The rule that decides when a prefill gives way between two layers, as every backend that yields uses it
#include <cstdio>

#include "core/prefill_yield.h"

static int g_fail = 0;
#define EXPECT(c)                                                                         \
    do {                                                                                  \
        if (!(c)) {                                                                       \
            fprintf(stderr, "%s:%d: expectation violated: %s\n", __FILE__, __LINE__, #c); \
            g_fail++;                                                                     \
        }                                                                                 \
    } while (0)

using namespace tona::backend;

static PrefillYield hook(double budget, double pause, double* clock) {
    PrefillYield y;
    y.fn = [](double) {};
    y.budget_ms = budget;
    y.pause_ms = pause;
    y.clock_ms = [clock] { return *clock; };
    return y;
}

int main() {
    double now = 1000;
    // The slice is the budget; a backend that promises a shorter stall shortens it, never lengthens it
    EXPECT(make_yield_state(hook(1000, 0, &now)).budget_ms == 1000);
    EXPECT(make_yield_state(hook(1000, kPrefillPauseMs, &now)).budget_ms == kPrefillPauseMs);
    EXPECT(make_yield_state(hook(100, kPrefillPauseMs, &now)).budget_ms == 100);
    EXPECT(make_yield_state(hook(1000, kPrefillPauseMs, &now)).slice_start_ms == 1000);
    EXPECT(!make_yield_state(PrefillYield{}).enabled());

    // Layers of 40 ms with a 250 ms budget: the pause comes before the layer that would end beyond it
    PrefillYieldState s = make_yield_state(hook(1000, kPrefillPauseMs, &now));
    EXPECT(!s.should_yield_layer(1000 + 160, 3, 40, false, 40));  // 160 + 40 = 200 < 250
    EXPECT(s.should_yield_layer(1000 + 210, 4, 40, false, 40));   // 210 + 40 = 250
    EXPECT(!s.should_yield_layer(1000 + 210, 4, 40, false));      // without the estimate it waits one layer longer
    EXPECT(s.should_yield_layer(1000 + 250, 5, 40, false));
    EXPECT(!s.should_yield_layer(1000 + 900, 39, 40, false));  // never after the last layer: the chunk boundary does
    EXPECT(s.should_yield_group(1000 + 250));
    EXPECT(!s.should_yield_group(1000 + 249));
    s.note_yield(1300, 3.0);
    EXPECT(!s.should_yield_layer(1300 + 100, 8, 40, false, 40));

    if (g_fail == 0) printf("prefill yield rule: ok\n");
    return g_fail ? 1 : 0;
}
