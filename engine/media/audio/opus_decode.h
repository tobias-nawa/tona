// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Bounded RFC 3533 / RFC 7845 Ogg Opus page demuxer and in-process libopus decoder.
#pragma once

#include <cstddef>
#include <string_view>
#include <vector>

#include "media/audio/types.h"
#include "media/audio/wav.h"

namespace tona::audio {

// Decodes an Ogg Opus (.opus / .ogg with OpusHead) stream in-process to 16 kHz mono float32 PCM.
// Respects RFC 7845 pre-skip, granule_position end trimming, output gain, and strict output sample caps.
AudioResult<std::vector<float>> decode_opus_pcm16k(std::string_view bytes,
                                                   size_t max_output_samples = kMaxDecodedSamples);

}  // namespace tona::audio
