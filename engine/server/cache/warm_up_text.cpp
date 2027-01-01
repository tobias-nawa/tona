// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <array>
#include <string>
#include <string_view>

#include "base/env.h"
#include "server/cache/warm_up.h"

namespace tona::server {

std::string warm_up_text() {
    std::string s;
    for (int i = 0; s.size() < 1400; i++)
        s += "int add_" + std::to_string(i) +
             "(int a, int b) {\n    // sum of the two arguments\n    return a + b;\n}\n";
    return s;
}

namespace {

// The registry names measured to need it. CUDA and Metal are not listed until the check in measurement.md has run.
constexpr std::array<std::string_view, 0> kWarmUpBackends{};

}  // namespace

bool warm_up_backend(std::string_view backend_name) {
    for (const std::string_view name : kWarmUpBackends)
        if (name == backend_name) return true;
    return false;
}

bool warm_up_enabled(bool backend_needs_warm_up) {
    return tona::env::integer("TONA_WARMUP", backend_needs_warm_up ? 1 : 0) != 0;
}

}  // namespace tona::server
