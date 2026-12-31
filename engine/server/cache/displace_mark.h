// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The state of a displacement (issue #1644): a request waits for the slot of a conversation that the RAM stash refuses,
// while that conversation is written to the SSD in pieces (Generator::wait_for_displacement, server/displace.cpp).
#pragma once

#include <chrono>
#include <cstdint>
#include <vector>

#include "core/backend.h"

namespace tona::server {

// One conversation state: the slot and a hash of the tokens of its restore point. A conversation that grows, or another
// one in the slot, is another state and gets a new decision.
struct DisplaceMark {
    bool running = false;   // pieces_ is the file of this state and a request waits for it: it goes on with every pump
    bool given_up = false;  // the file did not end in time, or was dropped by the budget rule: no blocking write either
    int slot = -1;
    uint64_t key = 0;
    std::chrono::steady_clock::time_point until{};  // the request waits at most as long as computing the tokens again

    bool is(int s, uint64_t k) const { return slot == s && key == k; }
};

inline uint64_t tokens_key(const std::vector<int32_t>& t) {
    uint64_t h = 1469598103934665603ull ^ t.size();  // FNV-1a
    for (const int32_t v : t) h = (h ^ static_cast<uint32_t>(v)) * 1099511628211ull;
    return h;
}

// A backend that reads its restore point in pieces: the head and one piece in RAM, not the conversation
inline bool reads_in_pieces(const backend::Backend& be) {
    return be.stash_in_pieces() && !be.stash_plane_bytes().empty();
}

inline std::chrono::steady_clock::time_point deadline_after(double seconds) {
    using clock = std::chrono::steady_clock;
    if (!(seconds < 1e6)) return clock::time_point::max();  // before a prefill was measured: no limit
    return clock::now() + std::chrono::duration_cast<clock::duration>(std::chrono::duration<double>(seconds));
}

}  // namespace tona::server
