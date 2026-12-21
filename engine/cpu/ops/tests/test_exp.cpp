// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// exp_inplace against std::exp: the same floats on glibc (which the vector kernel reproduces), within 1 ulp elsewhere.
// TONA_EXP_EXHAUSTIVE=1 walks every float between -104 and 90 (about 2.4 billion, a few minutes).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "cpu/ops/exp_f32.h"

namespace {

using namespace tona::cpu::ops;

int g_failures = 0;
int64_t g_checked = 0;

bool acceptable(float got, float want) {
    uint32_t a, b;
    std::memcpy(&a, &got, 4);
    std::memcpy(&b, &want, 4);
    if (a == b) return true;
    if (std::isnan(got) && std::isnan(want)) return true;
#ifndef __GLIBC__
    if (std::fabs(got - want) <= std::fabs(want) * 1.2e-7f) return true;
#endif
    return false;
}

void check_block(const std::vector<float>& in) {
    std::vector<float> out = in;
    exp_inplace(out.data(), static_cast<int64_t>(out.size()));
    for (size_t i = 0; i < in.size(); ++i) {
        ++g_checked;
        if (!acceptable(out[i], std::exp(in[i])) && g_failures++ < 10) {
            std::fprintf(stderr, "FAIL: exp(%.9g) = %.9g, want %.9g\n", in[i], out[i], std::exp(in[i]));
        }
    }
}

void walk(uint32_t lo, uint32_t hi, bool negative) {
    std::vector<float> block;
    block.reserve(1 << 20);
    for (uint64_t b = lo; b <= hi; ++b) {
        const uint32_t bits = static_cast<uint32_t>(b) | (negative ? 0x80000000u : 0u);
        float f;
        std::memcpy(&f, &bits, 4);
        block.push_back(f);
        if (block.size() == block.capacity()) {
            check_block(block);
            block.clear();
        }
    }
    check_block(block);
}

}  // namespace

int main() {
    check_block({0.0f,    -0.0f,   1.0f,    -1.0f, 87.99f,   -87.99f,   88.0f, -88.0f, 88.5f,
                 -100.0f, -103.9f, -104.5f, 89.0f, INFINITY, -INFINITY, NAN,   1e-30f, -1e-30f,
                 5e-45f,  -5e-45f, 0.5f,    -0.5f, -87.3f,   0.693147f, 1e30f});
    // a deterministic spread over the range softmax uses, with tails of every length
    std::vector<float> v;
    uint32_t x = 12345;
    for (int n = 1; n <= 40; ++n) {
        v.clear();
        for (int i = 0; i < n; ++i) {
            x = x * 1664525u + 1013904223u;
            v.push_back(-static_cast<float>(x >> 8) / 16777216.0f * 110.0f);
        }
        check_block(v);
    }
    v.clear();
    for (int i = 0; i < (4 << 20); ++i) {
        x = x * 1664525u + 1013904223u;
        v.push_back((static_cast<float>(x >> 8) / 16777216.0f * 2.0f - 1.0f) * 100.0f);
    }
    check_block(v);
    if (const char* e = std::getenv("TONA_EXP_EXHAUSTIVE"); e && *e == '1') {
        walk(0, 0x42b40000u, false);  // 0 .. 90
        walk(1, 0x42d00000u, true);   // -1e-45 .. -104
    }
    std::printf("exp: %lld values, %d failures\n", static_cast<long long>(g_checked), g_failures);
    return g_failures == 0 ? 0 : 1;
}
