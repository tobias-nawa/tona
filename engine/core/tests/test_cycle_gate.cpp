// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Tests for the gate that decides whether a cycle drafts
#include <cstdio>

#include "core/spec/cycle_gate.h"

static int g_fail = 0;
#define EXPECT(c)                                                                         \
    do {                                                                                  \
        if (!(c)) {                                                                       \
            fprintf(stderr, "%s:%d: expectation violated: %s\n", __FILE__, __LINE__, #c); \
            g_fail++;                                                                     \
        }                                                                                 \
    } while (0)

using tona::spec::CycleGate;

// Runs n cycles; a speculative cycle brings spec_tok tokens in spec_ms, a plain one 1 token in 11 ms
static int run(CycleGate& g, int n, double spec_tok, double spec_ms) {
    int spec = 0;
    for (int i = 0; i < n; i++) {
        if (g.use_spec())
            spec++, g.observe((int)spec_tok, spec_ms);
        else
            g.observe(1, 11.0);
    }
    return spec;
}

static void test_good_acceptance_stays_speculative() {
    CycleGate g;
    const int spec = run(g, 400, 4, 28.0);  // 0.143 tokens/ms against 0.091
    EXPECT(spec > 370);
    EXPECT(g.spec_rate() > g.plain_rate());
}

static void test_low_acceptance_goes_plain() {
    CycleGate g;
    const int spec = run(g, 400, 2, 25.0);  // 0.08 tokens/ms against 0.091
    EXPECT(spec < 120);                     // warm-up, probe bursts
}

static void test_recovers_when_acceptance_rises() {
    CycleGate g;
    run(g, 200, 2, 25.0);
    const int spec = run(g, 300, 4, 28.0);
    EXPECT(spec > 200);
}

int main() {
    test_good_acceptance_stays_speculative();
    test_low_acceptance_goes_plain();
    test_recovers_when_acceptance_rises();
    if (g_fail) return 1;
    printf("cycle_gate: ok\n");
    return 0;
}
