// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// AAC through the AAC decoder library that the Linux system already has (fdk-aac, libfdk-aac.so.2). Nothing is shipped,
// linked, or built against: the library is opened at run time with dlopen from the system library folders only, the few
// functions are declared here, and an unknown library version is refused. The container work (MP4 boxes, ADTS frames,
// the AudioSpecificConfig in esds) is done by Tona's own bounded parsers; the library only sees single access units.
#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "media/audio/types.h"

namespace tona::audio {

struct AacLoadOptions {
    // Folders searched for libfdk-aac.so.2, in order. Empty means the system folders. Tests pass their own.
    std::vector<std::string> dirs;
    // The system rule: the library and its folder belong to root and are not writable by others.
    bool require_root_owner = true;
    // Decode in the helper process (Linux). Only tests turn this off, to run the library under sanitizers.
    bool isolate = true;
    // The helper program; empty means `tona` next to the running executable. Tests give their own.
    std::string helper;
};

// A library version the decoder module accepts: module "AAC Decoder Lib", major version 3, minor 0 to 2.
struct AacLibVersion {
    int module_id = 0;
    int version = 0;
    std::string version_str;
};
bool aac_version_accepted(const AacLibVersion& v);

// True when the helper starts and finds a usable library.
bool aac_system_available(const AacLoadOptions& opts = {});

// AAC in an MP4/M4A track, and AAC in ADTS frames. When the library is missing or unusable the error is the one plain
// sentence of aac_unsupported_error() (Linux) and the OS decoders handle AAC on macOS and Windows.
AudioResult<std::vector<float>> decode_aac_mp4(std::string_view bytes, size_t max_output_samples,
                                               const AacLoadOptions& opts = {});
AudioResult<std::vector<float>> decode_aac_adts(std::string_view bytes, size_t max_output_samples,
                                                const AacLoadOptions& opts = {});

// The AudioSpecificConfig (2 bytes) for an ADTS header; empty when the header is invalid.
std::string asc_from_adts(const unsigned char* hdr);
// The AudioSpecificConfig inside an MP4 'esds' box payload; empty when it is missing or not AAC.
std::string asc_from_esds(std::string_view esds);

}  // namespace tona::audio
