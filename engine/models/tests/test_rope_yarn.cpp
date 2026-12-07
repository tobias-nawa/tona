// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// backend/rope_yarn.h against reference values computed by tools/gen_yarn_ref.py (the formula of transformers
// `_compute_yarn_parameters`, independent of the multiplier form of the header), and the environment switch.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <stdexcept>
#include <vector>

#include "models/rope_yarn.h"
#include "testing/test_support.h"

namespace {

constexpr double BASE = 1.0e7;

double native_freq(int i) { return std::pow(BASE, -2.0 * i / 64); }

void test_reference(const char* path) {
    std::ifstream in(path);
    EXPECT(in.good());
    double factor = 0, mscale = 0;
    int cases = 0;
    while (in >> factor >> mscale) {
        const auto t = tona::rope::yarn_table(factor, tona::rope::yarn_default_mscale(factor), BASE);
        EXPECT(std::fabs(t.mscale - mscale) < 1e-6);
        for (int i = 0; i < tona::rope::YARN_PAIRS; i++) {
            double ref = 0;
            in >> ref;
            EXPECT(std::fabs(native_freq(i) * t.mul[i] - ref) <= 1e-12 * ref);
        }
        cases++;
    }
    EXPECT(cases == 4);
}

void test_shape_and_off() {
    // pairs 0-14 keep the native frequency, 22-31 run at 1/4 (research/32 section 1.2)
    const auto t = tona::rope::yarn_table(4.0, 1.0, BASE);
    for (int i = 0; i <= 14; i++) EXPECT(t.mul[i] == 1.0);
    for (int i = 22; i < 32; i++) EXPECT(t.mul[i] == 0.25);
    EXPECT(t.mul[15] < 1.0 && t.mul[15] > t.mul[21] && t.mul[21] > 0.25);
    EXPECT(t.mscale == 1.0f);
    const auto off = tona::rope::yarn_table(1.0, 1.7, BASE);  // factor 1 is native whatever mscale says
    EXPECT(off.mscale == 1.0f && off.factor == 1.0);
    for (int i = 0; i < 32; i++) EXPECT(off.mul[i] == 1.0);
    EXPECT(std::fabs(tona::rope::yarn_default_mscale(4.0) - 1.1386294361) < 1e-9);
}

// Closed formula of transformers `_compute_yarn_parameters` for any n_rot, written without the multiplier form
double closed_freq(int i, int n_rot, double factor) {
    const double pi = 3.14159265358979323846;
    auto corr = [&](double rot) { return n_rot * std::log(262144.0 / (rot * 2.0 * pi)) / (2.0 * std::log(BASE)); };
    const double low = std::max(std::floor(corr(32)), 0.0);
    double high = std::min(std::ceil(corr(1)), (double)(n_rot - 1));
    if (low == high) high += 0.001;
    const double ramp = std::clamp((i - low) / (high - low), 0.0, 1.0);
    const double inv_extra = std::pow(BASE, -2.0 * i / n_rot), inv_inter = inv_extra / factor;
    return inv_inter * ramp + inv_extra * (1.0 - ramp);
}

void test_n_rot() {
    for (const int n_rot : {32, 64, 128, 256}) {
        const auto off = tona::rope::yarn_table(1.0, 1.0, BASE, n_rot);
        const auto on = tona::rope::yarn_table(4.0, 1.0, BASE, n_rot);
        EXPECT(off.pairs == n_rot / 2 && on.pairs == n_rot / 2);
        for (int i = 0; i < n_rot / 2; i++) {
            EXPECT(off.mul[i] == 1.0);
            const double want = closed_freq(i, n_rot, 4.0);
            EXPECT(std::fabs(std::pow(BASE, -2.0 * i / n_rot) * on.mul[i] - want) <= 1e-12 * want);
            const auto cs = tona::rope::pair_cos_sin(on, n_rot, 1000, (float)BASE, i);
            EXPECT(std::fabs(cs.c - std::cos(1000.0 * want)) < 1e-12 &&
                   std::fabs(cs.s - std::sin(1000.0 * want)) < 1e-12);
        }
        // the cache is keyed by n_rot: two sizes never share a table
        EXPECT(tona::rope::yarn_active(BASE, n_rot).pairs == n_rot / 2);
    }
    // n_rot 64 keeps the table of before: the 32 entries equal the reference file's formula (test_reference)
    EXPECT(&tona::rope::yarn_active(BASE) == &tona::rope::yarn_active(BASE, 64));
}

template <class E, class F>
bool throws_as(F&& f) {
    try {
        f();
    } catch (const E&) {
        return true;
    } catch (const std::exception&) {
        return false;  // another exception type: the refusal is not the one expected
    }
    return false;
}

void test_refusals() {
    using tona::rope::yarn_table;
    EXPECT((throws_as<std::invalid_argument>([] { yarn_table(1.0, 1.0, BASE, 0); })));
    EXPECT((throws_as<std::invalid_argument>([] { yarn_table(1.0, 1.0, BASE, 63); })));
    EXPECT((throws_as<std::invalid_argument>([] { yarn_table(4.0, 1.0, BASE, 258); })));
    const auto t = yarn_table(4.0, 1.0, BASE, 64);
    EXPECT((throws_as<std::out_of_range>([&] { tona::rope::pair_cos_sin(t, 64, 1, (float)BASE, 32); })));
    EXPECT((throws_as<std::out_of_range>([&] { tona::rope::pair_cos_sin(t, 64, 1, (float)BASE, -1); })));
    EXPECT((throws_as<std::out_of_range>([&] { tona::rope::pair_cos_sin(t, 128, 1, (float)BASE, 0); })));
    EXPECT((!throws_as<std::out_of_range>([&] { tona::rope::pair_cos_sin(t, 64, 1, (float)BASE, 31); })));
}

// The model fingerprints: off adds nothing, so the fingerprints of before stay valid; on adds the 32 pairs and mscale
void test_fingerprint() {
    tona::test::unset_env("TONA_ROPE_YARN"), tona::test::unset_env("TONA_YARN_MSCALE");
    tona::Hasher off;
    tona::rope::hash_yarn(off, 1.0e6);
    EXPECT(off.digest() == tona::Hasher::BASIS);
    tona::test::set_env("TONA_ROPE_YARN", "4");
    const auto t = tona::rope::yarn_table(4.0, tona::rope::yarn_default_mscale(4.0), 2.0e6);
    tona::Hasher want, on;
    want.bytes(t.mul, tona::rope::YARN_PAIRS * sizeof(double));
    want.value(t.mscale);
    tona::rope::hash_yarn(on, 2.0e6);
    EXPECT(on.digest() == want.digest() && on.digest() != tona::Hasher::BASIS);
    tona::test::unset_env("TONA_ROPE_YARN");
}

void test_env() {
    tona::test::unset_env("TONA_ROPE_YARN"), tona::test::unset_env("TONA_YARN_MSCALE");
    EXPECT(tona::rope::yarn_from_env(BASE).factor == 1.0);
    for (const char* off : {"off", "0", ""}) {
        tona::test::set_env("TONA_ROPE_YARN", off);
        EXPECT(tona::rope::yarn_from_env(BASE).factor == 1.0);
    }
    tona::test::set_env("TONA_ROPE_YARN", "4");
    auto t = tona::rope::yarn_from_env(BASE);
    EXPECT(t.factor == 4.0 && std::fabs(t.mscale - 1.1386294f) < 1e-6f);
    tona::test::set_env("TONA_YARN_MSCALE", "1.0");
    EXPECT(tona::rope::yarn_from_env(BASE).mscale == 1.0f);
    tona::test::unset_env("TONA_ROPE_YARN"), tona::test::unset_env("TONA_YARN_MSCALE");
}

}  // namespace

int main(int argc, char** argv) {
    return tona::test::run("test_rope_yarn", [&] {
        test_reference(argc > 1 ? argv[1] : "tests/data/yarn_ref.txt");
        test_shape_and_off();
        test_n_rot();
        test_refusals();
        test_fingerprint();
        test_env();
    });
}
