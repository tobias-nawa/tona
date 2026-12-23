// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Which replay sessions a test runs (#1637): all of them, the reduced grid of a normal build, or one small variant of
// each kind under AddressSanitizer.
#pragma once

#include <algorithm>
#include <cstdlib>
#include <initializer_list>

#include "shape_session.h"
#include "testing/sanitizer.h"

namespace tona::context::shape_test {

// Which sessions of a kind run. TONA_TEST_FULL=1: every window and both agents. Otherwise every kind of session runs,
// with the windows that carry its checks and the second agent in the first variant only; under AddressSanitizer (about
// 20 times slower) one small variant of each kind, and the skipped ones are named on stderr.
enum class Grid { Full, Normal, Sanitized };

inline Grid grid() {
    if (const char* full = std::getenv("TONA_TEST_FULL"); full != nullptr && full[0] == '1') return Grid::Full;
    return tona::test::kAddressSanitized ? Grid::Sanitized : Grid::Normal;
}

// `variant` counts the sessions of one kind for one agent in loop order; `normal` and `sanitized` list the variants
// that run for Claude, `pi` says whether the first variant also runs for Pi
inline bool take(Agent a, size_t variant, std::initializer_list<size_t> normal, std::initializer_list<size_t> sanitized,
                 bool pi) {
    const Grid g = grid();
    if (g == Grid::Full) return true;
    if (a == Agent::Pi) return pi && variant == 0;
    const auto& list = g == Grid::Normal ? normal : sanitized;
    return std::find(list.begin(), list.end(), variant) != list.end();
}

// Names the sessions a sanitized run leaves out
inline void note_grid() {
    if (grid() == Grid::Sanitized)
        tona::test::note_skipped_under_asan("shape sessions",
                                            "one small variant of each kind; TONA_TEST_FULL=1 runs all");
}

}  // namespace tona::context::shape_test
