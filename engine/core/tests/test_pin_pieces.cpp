// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// core/memory/pin_pieces.h: the start set when not all pieces fit, the give-back and take-back order, no piece held
// twice or lost, and a balloon trace next to the pieces
#include <cstdint>
#include <vector>

#include "core/memory/pin_pieces.h"
#include "testing/test_support.h"

using tona::backend::pin_start_set;
using tona::backend::PinPiece;
using tona::backend::PinPieces;
using tona::backend::RamSample;

#define EXPECT(c) tona::test::check((c), __FILE__, __LINE__, #c)

namespace {

constexpr int64_t GB = 1'000'000'000, MB = 1'000'000;

std::vector<PinPiece> layers(int n, int64_t bytes) {
    std::vector<PinPiece> p(static_cast<size_t>(n));
    for (int i = 0; i < n; i++) p[static_cast<size_t>(i)] = {bytes, 100 - i};  // layer 0 is the most used
    return p;
}

void start_set() {
    const auto p = layers(10, 500 * MB);
    const std::vector<bool> half = pin_start_set(p, 2'600 * MB);  // five fit
    int n = 0;
    for (size_t i = 0; i < half.size(); i++) n += half[i], EXPECT(half[i] == (i < 5));  // the most used five
    EXPECT(n == 5);
    EXPECT(pin_start_set(p, 100 * GB) == std::vector<bool>(10, true));
    EXPECT(pin_start_set(p, 100 * MB) == std::vector<bool>(10, false));
    // a piece that does not fit is skipped, smaller ones after it still go in
    std::vector<PinPiece> mixed = {{900 * MB, 9}, {300 * MB, 8}, {300 * MB, 7}};
    EXPECT(pin_start_set(mixed, 700 * MB) == (std::vector<bool>{false, true, true}));
    // without a profile (use 0 everywhere) the first layers go in
    std::vector<PinPiece> flat(4, PinPiece{GB, 0});
    EXPECT(pin_start_set(flat, 2 * GB) == (std::vector<bool>{true, true, false, false}));
}

RamSample at(double t, int64_t free) {
    RamSample s;
    s.now_s = t, s.free = free, s.pass_running = false;
    return s;
}

// Tight RAM: the least used held pieces go, enough to reach the target, never a piece that is not held
void give_and_take() {
    PinPieces tier(layers(8, 500 * MB), std::vector<bool>(8, true), 4 * GB, true);
    const PinPieces::Step s = tier.step(at(0, 1 * GB));  // R 4 GB: tight below 2 GB, target 3 GB: needs 2 GB
    EXPECT(s.give.size() == 4);
    EXPECT(s.give[0] == 7 && s.give[3] == 4);  // the least used first
    for (uint32_t l : s.give) tier.gave(l);
    EXPECT(tier.held_bytes() == 2 * GB);
    // calm for long enough: the most used given-back piece comes back first, one at a time
    PinPieces::Step t;
    for (int tick = 2; tick < 200 && t.take < 0; ++tick) t = tier.step(at(static_cast<double>(tick), 14 * GB));
    EXPECT(t.take == 4);
    EXPECT(t.give.empty());
    tier.took(static_cast<uint32_t>(t.take));
    EXPECT(tier.held(4) && !tier.held(5));
}

// The tier never grows past the bytes it held at the start: the user's RAM limit decided that budget
void no_growth_past_the_start() {
    std::vector<bool> half(8, false);
    for (int i = 0; i < 4; i++) half[static_cast<size_t>(i)] = true;
    PinPieces tier(layers(8, 500 * MB), half, 4 * GB, true);
    for (int t = 0; t < 600; t++) {
        const PinPieces::Step s = tier.step(at(t, 40 * GB));  // plenty of free RAM, all calm
        EXPECT(s.take < 0 && s.give.empty());
    }
    EXPECT(tier.held_bytes() == 2 * GB);
}

// A balloon of 20 s every 90 s: the held bytes fall while it is up, come back after it, and the pieces are never
// held twice
void balloon() {
    PinPieces tier(layers(40, 500 * MB), std::vector<bool>(40, true), 4 * GB, true);
    int64_t min_held = tier.total_bytes();
    for (int t = 0; t < 1500; t++) {
        const bool up = t < 900 && t % 90 >= 30 && t % 90 < 50;  // then 600 s without the balloon
        const int64_t free = 40 * GB - tier.held_bytes() - (up ? 24 * GB : 0);
        const PinPieces::Step s = tier.step(at(t, free));
        for (uint32_t l : s.give) {
            EXPECT(tier.held(l));
            tier.gave(l);
        }
        if (s.take >= 0) {
            EXPECT(!tier.held(static_cast<uint32_t>(s.take)));
            tier.took(static_cast<uint32_t>(s.take));
        }
        min_held = std::min(min_held, tier.held_bytes());
    }
    EXPECT(min_held < tier.total_bytes());
    EXPECT(tier.held_bytes() == tier.total_bytes());  // all back once the balloon is gone
}

}  // namespace

int main() {
    return tona::test::run("pin_pieces", [] {
        start_set();
        give_and_take();
        no_growth_past_the_start();
        balloon();
    });
}
