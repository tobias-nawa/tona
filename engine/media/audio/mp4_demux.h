// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Minimal ISO base media (M4A/MP4/MOV) reader: finds the first audio track and lists its sample byte ranges.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace tona::audio {

struct Mp4Sample {
    uint64_t offset = 0;
    uint32_t size = 0;
};

struct Mp4AudioTrack {
    std::string codec;         // sample-entry fourcc such as "alac" or "mp4a"
    uint32_t channels = 0;     // from the sample entry (informational)
    uint32_t sample_rate = 0;  // from the sample entry (informational)
    std::string codec_config;  // payload of the box inside the sample entry ('alac', 'esds', ...), version word kept
    std::vector<Mp4Sample> samples;
};

// Parses `bytes`. On failure returns false and sets `error` to a short reason. Every offset is bounds checked against
// `bytes`; box nesting, box count, and sample count are capped so a hostile file cannot cost more than its own size.
bool parse_mp4_audio(std::string_view bytes, Mp4AudioTrack& track, std::string& error);

}  // namespace tona::audio
