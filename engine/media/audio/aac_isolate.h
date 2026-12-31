// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Runs the AAC decoder in a helper process (Linux). The server starts `tona --tona-aac-helper` from its own folder
// with posix_spawn (a fresh process image: nothing of the server's memory, threads, GPU mappings, keys, or
// descriptors), a clean environment, and one socket pair as stdin and stdout. The helper restricts itself (see
// aac_helper.h). The server streams access units in, validates every decoded record that comes back, and kills the
// helper at a wall-clock limit. Where the helper cannot be started the call fails closed.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace tona::audio::isolate {

// Receives decoded frames; returns false to stop (output cap reached or inconsistent stream).
using Emit = std::function<bool(const int16_t* pcm, int frames, int channels, int rate)>;
// Gives the next access unit; false at the end.
using Units = std::function<bool(std::string& unit)>;

enum class Outcome { Ok, Damaged, Stopped, Unavailable, LibraryMissing };

struct Job {
    std::string helper;             // absolute path of the program to start
    std::vector<std::string> args;  // its arguments after argv[0]
    std::string asc;                // AudioSpecificConfig, sent first
    Units next_unit;
};

struct Limits {
    int wall_ms = 300000;
};

// The wall-clock budget from the input size: the time the helper needs to start plus the time to decode `input_bytes`
// at the slowest rate still accepted. Measured on Windows 11 with the Media Foundation helper: 4.9 MB of AAC-LC
// (557 s of audio) decoded in 1.0 s, about 4.8 MB/s including the start. The floor is 1/20 of that, so a slow or busy
// machine is not cut off, while a helper that has stopped is ended in minutes at most, not after a fixed five.
inline constexpr size_t kMinDecodeBytesPerSecond = 240 * size_t{1024};
inline constexpr int kHelperStartupMs = 10000;

inline Limits limits_for(size_t input_bytes) {
    const size_t decode_ms = input_bytes * 1000 / kMinDecodeBytesPerSecond;
    return Limits{static_cast<int>(std::min<size_t>(kHelperStartupMs + decode_ms, 24ULL * 3600 * 1000))};
}

// The helper program that belongs to this process: `tona` in the folder of the running executable. Empty when the
// folder cannot be determined.
std::string default_helper();

Outcome run(const Job& job, const Emit& on_frame, const Limits& limits = {});

}  // namespace tona::audio::isolate
