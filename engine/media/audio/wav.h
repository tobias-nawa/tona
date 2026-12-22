// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Built-in WAV/RIFF decoder, streaming 16 kHz Lanczos-3 resampler, and unified native audio entrypoint.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "media/audio/types.h"

namespace tona::audio {

// 2 hours at 16 kHz (~460 MB float32), bounded to keep in-memory audio buffers predictable.
inline constexpr size_t kMaxDecodedSamples = 16000ULL * 3600ULL * 2ULL;
inline constexpr int kMinSampleRate = 1000;
inline constexpr int kMaxSampleRate = 384000;
inline constexpr int kMaxChannels = 16;

struct PcmAudio {
    std::vector<float> samples;  // Mono float32 normalized to [-1.0, 1.0]
    int sample_rate = 0;
};

// Streaming Lanczos-3 windowed-sinc resampler producing output identical to resample_mono with bounded working memory.
class StreamingResampler {
public:
    explicit StreamingResampler(int src_rate, int target_rate = kTargetSampleRate,
                                size_t max_output_samples = kMaxDecodedSamples);

    bool push(const float* samples, size_t count);
    bool finish();
    void reserve_output(size_t count);

    bool overflowed() const { return overflow_; }
    std::vector<float>& output() { return out_; }
    const std::vector<float>& output() const { return out_; }

private:
    float sample_at(int64_t out_index, int64_t limit_in) const;
    void trim_history();
    void fail_overflow();

    int src_rate_ = 0;
    int target_rate_ = 0;
    size_t max_out_ = 0;
    double ratio_ = 1.0;
    double scale_ = 1.0;
    double support_ = 0.0;
    int64_t total_in_ = 0;
    int64_t base_in_ = 0;
    size_t next_out_ = 0;
    bool overflow_ = false;
    std::vector<float> buf_;
    std::vector<float> out_;
};

// Returns true when the buffer begins with a RIFF/WAVE container signature.
bool is_wav_container(std::string_view bytes);

// Decodes a RIFF/WAVE buffer (PCM 8/16/24/32-bit or IEEE float 32-bit, mono or multi-channel) to mono float32 PCM.
AudioResult<PcmAudio> decode_wav_mono(std::string_view bytes);

// Resamples mono float32 PCM from src_rate to target_rate (default 16 kHz) using a Lanczos-3 windowed-sinc kernel.
std::vector<float> resample_mono(const std::vector<float>& input, int src_rate, int target_rate = kTargetSampleRate);

// Decodes audio bytes in-process to 16 kHz mono float32 PCM (WAV, MP3, FLAC, OGG Vorbis, OGG Opus, AIFF, CAF, and ALAC
// in M4A on all OSes; AAC via native OS APIs on macOS and Windows). Never spawns external subprocesses.
AudioResult<std::vector<float>> decode_audio_to_pcm16k(std::string_view bytes, const std::string& filename = {},
                                                       size_t max_output_samples = kMaxDecodedSamples);

}  // namespace tona::audio
