// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Runs a decoder step in a forked child that has given up everything it does not need (Linux): no_new_privs, resource
// limits, and a seccomp filter that allows only memory management, futex, read, write, and exit. The child streams
// decoded 16-bit frames through a pipe; the parent validates every record. A decoder bug on hostile input then ends
// the child, not the server. Where this cannot be set up the call fails closed.
#pragma once

#include <cstdint>
#include <functional>

namespace tona::audio::isolate {

// Receives decoded frames; returns false to stop (output cap reached or inconsistent stream).
using Emit = std::function<bool(const int16_t* pcm, int frames, int channels, int rate)>;

enum class Outcome { Ok, Damaged, Stopped, Unavailable };

struct Limits {
    int max_frames_per_record = 2048;
    int max_channels = 8;
    unsigned long long address_space_bytes = 1ULL << 30;
    unsigned cpu_seconds = 120;
    int wall_ms = 300000;
};

// `child` runs inside the sandbox and returns 0 for a clean end or 1 for damaged input; it calls the Emit it is given
// for every decoded frame block. `on_frame` runs in the parent for each validated block.
Outcome run(const std::function<int(const Emit&)>& child, const Emit& on_frame, const Limits& limits = {});

}  // namespace tona::audio::isolate
