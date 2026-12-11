// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <string>

#include "base/env.h"
#include "server/warm_up.h"

namespace tona::server {

std::string warm_up_text() {
    std::string s;
    for (int i = 0; s.size() < 1400; i++)
        s += "int add_" + std::to_string(i) +
             "(int a, int b) {\n    // sum of the two arguments\n    return a + b;\n}\n";
    return s;
}

bool warm_up_enabled(bool backend_needs_warm_up) {
    return tona::env::integer("TONA_WARMUP", backend_needs_warm_up ? 1 : 0) != 0;
}

}  // namespace tona::server
