// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// How many int8 planes the activations of the hyper-connection products carry, per model. The cost of the Q8_0
// weights with one plane depends on the model, so the table holds what was measured, not a rule.
#pragma once

#include <cstring>
#include <string>

namespace tona::gpu {

struct HcPlanesEntry {
    const char* name_prefix;  // start of general.name
    int planes;               // 1: one int8 plane (the Q8_0 form of 2026-10-23), 2: two planes
};

// Decode nll of the form against the BF16 hyper-connection weights, paired over 64-token blocks (95% interval):
//   Coder (Qwen3.8-Flash-Next IQ1_M), 3,300 code tokens: one plane +0.0071 [+0.0008, +0.0136], two planes +0.0002
//     [-0.0052, +0.0054]: one plane fails the limit of 0.01 nat, two planes pass (research/measurements/
//     2026-12-23-mini-check-bounds.md).
//   Qwen4-35B-A3B Q4_K_M, 7,559 code tokens: one plane +0.0004 [-0.0040, +0.0050] and 8,471 prose tokens +0.0009
//     [-0.0040, +0.0061]: passes with one plane, and the second plane costs +1.9% decode time (15.44 against 15.73 ms
//     per pass), so there is no loss to win back.
// A model not listed takes two planes: the lower error costs at most that time.
inline constexpr HcPlanesEntry kHcPlanes[] = {{"Qwen4-35B", 1}};

inline int hc_planes_of(const std::string& general_name) {
    for (const HcPlanesEntry& e : kHcPlanes)
        if (general_name.compare(0, std::strlen(e.name_prefix), e.name_prefix) == 0) return e.planes;
    return 2;
}

}  // namespace tona::gpu
