// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// NVFP4 round trip of the Kolibri 1.1 reference: E2M1 values with one E4M3 scale per 16, ties to even
#include <cmath>
#include <cstdio>

#include "models/ref/ref_ops.h"

static int g_fail = 0;

static void expect(const char* what, bool ok) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        g_fail++;
    }
}

int main() {
    using tona::ref::e4m3_round;
    expect("e4m3 exact value", e4m3_round(0.3125f) == 0.3125f);
    expect("e4m3 rounds to nearest", e4m3_round(0.3f) == 0.3125f);
    expect("e4m3 subnormal step 2^-9", e4m3_round(0.0030f) == 2.0f * 0x1p-9f);
    expect("e4m3 saturates at 448", e4m3_round(1000.0f) == 448.0f);
    expect("e4m3 zero", e4m3_round(0.0f) == 0.0f);

    // amax 6 gives scale 1: the values are the E2M1 grid {0, .5, 1, 1.5, 2, 3, 4, 6}, ties to even
    float x[16] = {6.0f,   0.2f, -0.3f, 2.5f,  3.5f, 5.0f, 5.1f, 1.25f,
                   -1.75f, 0.0f, 0.24f, 0.26f, 4.9f, 1.0f, 2.9f, 3.1f};
    tona::ref::nvfp4_round(x, 16);
    const float want[16] = {6.0f,  0.0f, -0.5f, 2.0f, 4.0f, 4.0f, 6.0f, 1.0f,
                            -2.0f, 0.0f, 0.0f,  0.5f, 4.0f, 1.0f, 3.0f, 3.0f};
    bool same = true;
    for (int i = 0; i < 16; i++) same = same && x[i] == want[i];
    expect("E2M1 grid and ties to even", same);

    float y[32];
    for (int i = 0; i < 32; i++) y[i] = (i < 16 ? 1.0f : 100.0f) * (float)std::sin(0.7 * i + 0.3);
    float z[32];
    for (int i = 0; i < 32; i++) z[i] = y[i];
    tona::ref::nvfp4_round(z, 32);
    float again[32];
    for (int i = 0; i < 32; i++) again[i] = z[i];
    tona::ref::nvfp4_round(again, 32);
    bool idem = true, close = true;
    for (int i = 0; i < 32; i++) {
        idem = idem && again[i] == z[i];
        close = close && std::fabs(z[i] - y[i]) <= 0.25f * (i < 16 ? 1.0f : 100.0f);
    }
    expect("blocks use their own scale and the rounding is idempotent", idem);
    expect("error stays within a quarter of the block maximum", close);
    if (g_fail) return 1;
    std::printf("nvfp4: all cases equal\n");
    return 0;
}
