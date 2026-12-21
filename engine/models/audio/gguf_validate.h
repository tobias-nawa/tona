// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// GGUF tensor shape and element-count validators for audio model loaders: the shared readers of gguf/validate.h plus
// the audio frontend limits.
#pragma once

#include <cmath>
#include <cstdint>
#include <limits>

#include "gguf/validate.h"

namespace tona::models::audio {

using gguf_check::all_positive;
using gguf_check::get_checked_i32_array_or;
using gguf_check::get_checked_int_or;
using gguf_check::get_float_or;
using gguf_check::get_str_array_or;
using gguf_check::get_str_or;
using gguf_check::is_finite_in;
using gguf_check::is_finite_pos;
using gguf_check::is_in_range;
using gguf_check::is_power_of_two;
using gguf_check::req_f32_elems;
using gguf_check::req_linear_2d;
using gguf_check::req_pointwise_linear;
using gguf_check::req_tensor;

// Max acoustic frame step (60 s in ms); real ASR and diarization models use 10 to 80 ms.
constexpr int64_t kMaxAudioFrameMs = 60000;
// Max STFT FFT size and mel filterbank rows; real audio models use n_fft <= 2048 and n_mels <= 128.
constexpr int kMaxAudioFftSize = 65536;
constexpr int kMaxAudioMels = 4096;

struct AudioFrontendParams {
    int sample_rate = 0;
    int n_fft = 0;
    int win_length = 0;
    int hop_length = 0;
    int n_mels = 0;
    float pre_emphasis = 0.0f;
};

inline bool valid_audio_frontend(const AudioFrontendParams& p) {
    return all_positive({p.sample_rate, p.n_fft, p.win_length, p.hop_length, p.n_mels}) && p.n_fft >= 2 &&
           p.n_fft <= kMaxAudioFftSize && is_power_of_two(p.n_fft) && p.win_length <= p.n_fft &&
           p.n_mels <= kMaxAudioMels && is_finite_in(p.pre_emphasis, 0.0f, 1.0f);
}

inline bool valid_mel_freq_range(int sample_rate, float f_min, float f_max) {
    return std::isfinite(f_min) && std::isfinite(f_max) && f_min >= 0.0f && f_max > f_min &&
           static_cast<double>(f_max) <= static_cast<double>(sample_rate) * 0.5;
}

// Computes (hop_samples * subsampling * 1000) / sample_rate in 64-bit arithmetic without signed overflow.
// Returns 0 when inputs are non-positive, hop_samples * subsampling exceeds int, or frame_ms is out of range.
inline int checked_audio_frame_ms(int hop_samples, int subsampling, int sample_rate) {
    if (hop_samples <= 0 || subsampling <= 0 || sample_rate <= 0) return 0;
    const int64_t samples_per_frame = static_cast<int64_t>(hop_samples) * static_cast<int64_t>(subsampling);
    if (samples_per_frame > std::numeric_limits<int>::max()) return 0;
    const int64_t frame_ms = (samples_per_frame * 1000) / static_cast<int64_t>(sample_rate);
    if (frame_ms <= 0 || frame_ms > kMaxAudioFrameMs) return 0;
    return static_cast<int>(frame_ms);
}

}  // namespace tona::models::audio
