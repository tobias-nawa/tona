// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Stop-sequence matching for the token stream.
#pragma once

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

namespace tona::server {

// Finds the earliest stop whose match ends in the last new_bytes of pend (the longest one on a tie in position), so
// the text before the first stop in the output is what gets delivered, whatever the order of the list. Bytes before
// the window held no complete stop on the previous token, so only the last new_bytes + longest_stop bytes are
// searched: the cost per token no longer grows with the held-back text. Returns the match position and sets index,
// or npos.
inline size_t find_new_stop(const std::string& pend, size_t new_bytes, size_t longest_stop,
                            const std::vector<std::string>& stops, size_t& index) {
    const size_t start = pend.size() - std::min(pend.size(), new_bytes + longest_stop);
    size_t best = std::string::npos;
    for (size_t i = 0; i < stops.size(); ++i) {
        if (stops[i].empty()) continue;
        const size_t p = pend.find(stops[i], start);
        if (p == std::string::npos) continue;
        if (best == std::string::npos || p < best || (p == best && stops[i].size() > stops[index].size())) {
            best = p;
            index = i;
        }
    }
    return best;
}

}  // namespace tona::server
