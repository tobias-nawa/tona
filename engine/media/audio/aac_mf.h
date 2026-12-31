// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// AAC decoding with the Media Foundation AAC decoder transform (Windows). Only the AAC helper process uses it
// (aac_helper_win.cpp): it feeds single access units, the container work stays in Tona's own parsers. MF is opened from
// the system folder at run time, so a Windows edition without the Media Foundation pack reports "not available"
// instead of failing to start.
#pragma once

#include <string_view>

#include "media/audio/aac_lib.h"

namespace tona::audio::aac {

// True when Media Foundation and its AAC decoder transform are present (starts and stops MF).
bool mf_aac_available();

// Decodes every access unit with the AudioSpecificConfig `asc`; same contract as run_decoder.
Loop run_mf_decoder(std::string_view asc, const UnitSource& next, const FrameSink& emit);

// Channels and sample rate (before SBR) from an AudioSpecificConfig; false when it is not plain AAC or unsupported by
// the transform (no program config element, more than 6 channels).
struct AscFormat {
    int channels = 0;
    int rate = 0;
};
bool parse_asc(std::string_view asc, AscFormat& out);

}  // namespace tona::audio::aac
