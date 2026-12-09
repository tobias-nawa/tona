// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Sandboxed ffmpeg subprocess fallback for non-WAV audio containers (MP3/M4A/OGG/FLAC/MP4/MKV/AAC).
#pragma once

#include <string>
#include <string_view>
#include <vector>

#include "media/audio/types.h"

namespace tona::audio {

// Decodes non-WAV audio bytes to 16 kHz mono float32 PCM via ffmpeg with strict protocol/format allowlists,
// owner-only temporary files, wall-clock timeout, and sample-count cap.
AudioResult<std::vector<float>> decode_with_ffmpeg(std::string_view bytes, const std::string& filename);

}  // namespace tona::audio
