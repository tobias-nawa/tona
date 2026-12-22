// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Runs the AAC decoder in a helper process (Linux). The server starts `tona --tona-aac-helper` from its own folder
// with posix_spawn (a fresh process image: nothing of the server's memory, threads, GPU mappings, keys, or
// descriptors), a clean environment, and one socket pair as stdin and stdout. The helper restricts itself (see
// aac_helper.h). The server streams access units in, validates every decoded record that comes back, and kills the
// helper at a wall-clock limit. Where the helper cannot be started the call fails closed.
#pragma once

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

// The helper program that belongs to this process: `tona` in the folder of the running executable. Empty when the
// folder cannot be determined.
std::string default_helper();

Outcome run(const Job& job, const Emit& on_frame, const Limits& limits = {});

}  // namespace tona::audio::isolate
