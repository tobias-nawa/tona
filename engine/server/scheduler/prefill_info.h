// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What a request reports about its prefill, and why a generation ended (server/generator.h).
#pragma once

#include <cstddef>
#include <stdexcept>

namespace tona::server {

// The rows a request needs belong to a conversation that is answering now (backend::Backend::kv_blocker): the request
// waits and the engine decides by the priority of the roles which of the two is parked
struct RoomBusy : std::runtime_error {
    using std::runtime_error::runtime_error;
};

enum class Stop { eos, length, callback, loop };  // loop: ended by the loop guard, sent as length

struct PrefillInfo {
    size_t reused = 0;    // tokens that were not recomputed
    size_t computed = 0;  // freshly computed tokens
    size_t ckpt = 0;      // position of the checkpoint created by this request (0: none)
    size_t done = 0;      // warm-up: prompt tokens the state covers (all unless a real request interrupted it)
    double seconds = 0;
    double swap_ms = 0;     // fetching the conversation (new one: stashing the old one)
    double keep_ms = 0;     // saving the conversation that left the slot, to the SSD when the RAM stash refused it
    double disk_ms = 0;     // checkpoint read from the SSD (0: not)
    int slot = 0;           // 0: running conversation, 1: fetched from RAM, -1: new
    bool replayed = false;  // the fetch computed the conversation again (backend_.unstash_replays())
    bool tail = false;      // the last checkpoint of this request is the one before the fixed end of the prompt
    bool mapped = false;    // the SSD checkpoint was copied into the slot from its file: swap_ms is that copy
    bool aborted = false;   // warm-up: interrupted at a slice boundary
};

}  // namespace tona::server
