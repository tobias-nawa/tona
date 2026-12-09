// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Built-in WAV/RIFF decoder, 16 kHz mono windowed-sinc resampler, and optional ffmpeg fallback.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "media/audio/types.h"

namespace tona::audio {

// 2 hours at 16 kHz (~460 MB float32), strictly below INT32_MAX for libtranscribe's int n_samples ABI.
inline constexpr size_t kMaxDecodedSamples = 16000ULL * 3600ULL * 2ULL;

struct PcmAudio {
    std::vector<float> samples;  // Mono float32 normalized to [-1.0, 1.0]
    int sample_rate = 0;
};

// Returns true when the buffer begins with a RIFF/WAVE container signature.
bool is_wav_container(std::string_view bytes);

// Decodes a RIFF/WAVE buffer (PCM 8/16/24/32-bit or IEEE float 32-bit, mono or multi-channel) to mono float32 PCM.
AudioResult<PcmAudio> decode_wav_mono(std::string_view bytes);

// Resamples mono float32 PCM from src_rate to target_rate (default 16 kHz) using a Lanczos-3 windowed-sinc kernel.
std::vector<float> resample_mono(const std::vector<float>& input, int src_rate, int target_rate = kTargetSampleRate);

// Decodes WAV directly in C++; delegates non-WAV containers (MP3/M4A/OGG/FLAC/MP4/MKV) to optional system ffmpeg.
// Returns UnsupportedFormat with a plain-language message if a non-WAV file arrives and ffmpeg is unavailable.
AudioResult<std::vector<float>> decode_audio_to_pcm16k(std::string_view bytes, const std::string& filename = {});

}  // namespace tona::audio
