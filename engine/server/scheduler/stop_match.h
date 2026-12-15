// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Stop-sequence matching for the token stream.
#pragma once

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

namespace tona::server {

// Finds the first stop (in list order) whose match ends in the last new_bytes of pend. Bytes before them held no
// complete stop on the previous token, so only the last new_bytes + longest_stop bytes are searched: the cost per
// token no longer grows with the held-back text. Returns the match position and sets index, or npos.
inline size_t find_new_stop(const std::string& pend, size_t new_bytes, size_t longest_stop,
                            const std::vector<std::string>& stops, size_t& index) {
    const size_t start = pend.size() - std::min(pend.size(), new_bytes + longest_stop);
    for (size_t i = 0; i < stops.size(); ++i) {
        if (stops[i].empty()) continue;
        if (const size_t p = pend.find(stops[i], start); p != std::string::npos) {
            index = i;
            return p;
        }
    }
    return std::string::npos;
}

}  // namespace tona::server
