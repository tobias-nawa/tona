// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The arithmetic of option probabilities (core/option_probs.h): softmax over the whole row, read at the options.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "core/option_probs.h"

namespace {

void require(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "CHECK FAILED test_option_probs.cpp:%d: %s\n", line, expr);
        std::abort();
    }
}

#define CHECK(expr) require((expr), #expr, __LINE__)

bool close_to(double a, double b) { return std::fabs(a - b) < 1e-6; }

void test_renormalized_over_the_options() {
    using namespace tona::backend;
    // Four tokens; the options are 1 and 2 with logits 0 and ln 3: p = 1/4 and 3/4 among themselves
    const float row[4] = {-1.0f, 0.0f, std::log(3.0f), 5.0f};
    const OptionScore s = option_softmax(row, 4, {1, 2});
    CHECK(close_to(s.p[0], 0.25) && close_to(s.p[1], 0.75) && close_to(s.p[0] + s.p[1], 1.0));
    CHECK(s.top == 3);  // the model preferred a token that is no option
    CHECK(s.mass > 0 && s.mass < 0.05);
    double total = 0;
    for (const float v : row) total += std::exp(static_cast<double>(v));
    CHECK(close_to(s.mass, (1.0 + 3.0) / total));
}

void test_stable_with_large_logits() {
    using namespace tona::backend;
    const float row[3] = {1000.0f, 1000.0f, -1000.0f};
    const OptionScore s = option_softmax(row, 3, {0, 1, 2});
    CHECK(close_to(s.p[0], 0.5) && close_to(s.p[1], 0.5) && s.p[2] < 1e-12);
    CHECK(close_to(s.mass, 1.0));
}

void test_option_outside_the_row_throws() {
    using namespace tona::backend;
    const float row[2] = {0.0f, 0.0f};
    bool threw = false;
    try {
        option_softmax(row, 2, {2});
    } catch (const std::out_of_range&) {
        threw = true;
    }
    CHECK(threw);
}

}  // namespace

int main() try {
    test_renormalized_over_the_options();
    test_stable_with_large_logits();
    test_option_outside_the_row_throws();
    std::puts("option probs tests passed");
    return 0;
} catch (...) {
    return 2;
}
