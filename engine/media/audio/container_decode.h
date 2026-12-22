// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// In-process decoders for AIFF, CAF, and ALAC-in-M4A that need no OS codec: container parsers around PCM and ALAC.
// Used on Linux, where no OS audio framework is guaranteed (macOS and Windows keep their native decoders).
#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "media/audio/native_decode.h"
#include "media/audio/wav.h"

namespace tona::audio {

// Collects interleaved float frames, mixes them to mono, and resamples to 16 kHz with a hard output cap.
class PcmSink {
public:
    PcmSink(int src_rate, size_t max_out) : resampler_(src_rate, kTargetSampleRate, max_out) {}
    bool push(const float* interleaved, size_t frames, int channels);
    bool finish() { return resampler_.finish(); }
    bool overflowed() const { return resampler_.overflowed(); }
    std::vector<float>& output() { return resampler_.output(); }

private:
    StreamingResampler resampler_;
    std::vector<float> mono_;
};

AudioError audio_too_long_error();
// The message for AAC where no decoder is built in (Linux); macOS and Windows decode AAC with the OS.
AudioError aac_unsupported_error();

AudioResult<std::vector<float>> decode_aiff_caf_pcm16k(std::string_view bytes, size_t max_output_samples);
// True when the first audio track of an MP4/M4A file is ALAC.
bool mp4_holds_alac(std::string_view bytes);
// Opus audio in WebM/Matroska (what browsers record).
AudioResult<std::vector<float>> decode_webm_pcm16k(std::string_view bytes, size_t max_output_samples);
AudioResult<std::vector<float>> decode_mp4_pcm16k(std::string_view bytes, size_t max_output_samples);
AudioResult<std::vector<float>> decode_alac_packets_pcm16k(std::string_view cookie,
                                                           const std::vector<std::string_view>& packets,
                                                           size_t max_output_samples);

// Entry point for the Linux build of decode_platform_pcm16k.
AudioResult<std::vector<float>> decode_container_pcm16k(std::string_view bytes, AudioContainer container,
                                                        size_t max_output_samples);

}  // namespace tona::audio
