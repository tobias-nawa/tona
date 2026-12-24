// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// In-process container detection and codec dispatch for non-WAV audio (MP3, FLAC, OGG Vorbis, OGG Opus, OS-native M4A).
#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "media/audio/types.h"
#include "media/audio/wav.h"

namespace tona::audio {

enum class AudioContainer {
    Unknown = 0,
    Wav,
    Mp3,
    Flac,
    OggVorbis,
    OggOpus,
    Mp4M4a,
    AacAdts,
    WebmMkv,
    AiffCaf,
};

// Detects the container from header magic bytes first, falling back to the filename extension when needed.
AudioContainer detect_audio_container(std::string_view bytes, std::string_view filename = {});

// Short human-readable label for diagnostics and unsupported-format errors.
const char* container_name(AudioContainer container);

// One entry of what this build, on this system, reads. `available` is false only for AAC where no decoder exists
// (Linux without the system library, Windows without Media Foundation).
struct ReadableFormat {
    const char* name;
    bool available;
};

// The one table behind the unsupported-format error, the docs, and the test that decodes a sample of every entry.
std::vector<ReadableFormat> readable_formats();

// "WAV, MP3, ..." of the available entries.
std::string readable_formats_text();

// Downmixes interleaved float32 frames to mono, clamping non-finite or out-of-range samples to [-1.0, 1.0].
void mix_interleaved_to_mono(const float* src, size_t frames, int channels, std::vector<float>& mono_out);

// Decodes non-WAV audio bytes in-process to 16 kHz mono float32 PCM with strict output sample caps.
AudioResult<std::vector<float>> decode_native_audio(std::string_view bytes, const std::string& filename,
                                                    size_t max_output_samples = kMaxDecodedSamples);

// Internal per-codec streaming decoders (implemented in third_party/audio_codecs_impl.cpp and platform_decode.cpp).
AudioResult<std::vector<float>> decode_mp3_pcm16k(std::string_view bytes, size_t max_output_samples);
AudioResult<std::vector<float>> decode_flac_pcm16k(std::string_view bytes, size_t max_output_samples);
AudioResult<std::vector<float>> decode_vorbis_pcm16k(std::string_view bytes, size_t max_output_samples);
AudioResult<std::vector<float>> decode_platform_pcm16k(std::string_view bytes, const std::string& filename,
                                                       AudioContainer container, size_t max_output_samples);

}  // namespace tona::audio
