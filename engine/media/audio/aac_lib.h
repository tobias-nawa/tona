// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The AAC decoder library of the system (fdk-aac, libfdk-aac.so.2), opened at run time. Only the AAC helper process
// (tona --tona-aac-helper) uses this in production; nothing is shipped, linked, or built against. The library is
// searched in the system library folders only, never through the environment or the working directory.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace tona::audio::aac {

// The few functions of the library that are used, declared here (FDK aacdecoder_lib.h, version 3.x).
struct Api {
    void* (*open)(int transport, unsigned layers) = nullptr;
    void (*close)(void*) = nullptr;
    int (*config_raw)(void*, unsigned char**, const unsigned*) = nullptr;
    int (*fill)(void*, unsigned char**, const unsigned*, unsigned*) = nullptr;
    int (*decode)(void*, int16_t*, int, unsigned) = nullptr;
    struct StreamInfo {
        int sample_rate;
        int frame_size;
        int num_channels;
    };
    StreamInfo* (*info)(void*) = nullptr;
    // aacDecoder_SetParam; null in a library that lacks it (decoding then goes on with the library defaults).
    int (*set_param)(void*, int, int) = nullptr;
};

// The system folders searched when `dirs` is empty.
std::vector<std::string> system_dirs();

// Opens the first copy in `dirs` that is trusted (folder and file are not writable by group or others, and root-owned
// when `require_root`), has every symbol, and reports an accepted version. False when none does.
bool open_library(const std::vector<std::string>& dirs, bool require_root, Api& api);

// Receives decoded 16-bit frames; returns false to stop.
using FrameSink = std::function<bool(const int16_t* pcm, int frames, int channels, int rate)>;
// Gives the next access unit; false at the end.
using UnitSource = std::function<bool(std::string& unit)>;

enum class Loop { Ok, Damaged, Stopped };

// Decodes every access unit with the AudioSpecificConfig `asc`.
Loop run_decoder(const Api& api, std::string_view asc, const UnitSource& next, const FrameSink& emit);

}  // namespace tona::audio::aac
