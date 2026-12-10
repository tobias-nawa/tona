// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Log-mel spectrogram frontend for Parakeet, Cohere, and Nemotron audio models.
#pragma once

#include <cstddef>
#include <vector>

namespace tona::models::audio::dsp {

enum class PadMode {
    Reflect,
    Constant,
};

enum class WindowKind {
    HannPeriodic,
    HannSymmetric,
};

enum class NormalizeMode {
    PerFeature,
    None,
};

struct MelConfig {
    int sample_rate = 16000;
    int n_fft = 512;
    int win_length = 400;
    int hop_length = 160;
    int n_mels = 128;
    float f_min = 0.0f;
    float f_max = 8000.0f;
    float pre_emphasis = 0.97f;
    // NeMo FilterbankFeatures default: log_zero_guard_value = 2^-24
    float log_zero_guard = 5.960464477539063e-08f;
    float norm_eps = 1e-5f;
    bool drop_last_frame = true;  // NeMo uses n_samples / hop_length valid frames
    PadMode pad_mode = PadMode::Reflect;
    WindowKind window_kind = WindowKind::HannPeriodic;
    NormalizeMode normalize = NormalizeMode::PerFeature;
    // Optional GGUF-embedded window (length win_length or n_fft) and filterbank ([n_mels, n_fft/2 + 1]).
    std::vector<float> custom_window;
    std::vector<float> custom_mel_fb;
};

struct MelSpectrogram {
    int n_frames = 0;
    int n_mels = 0;
    // Row-major [n_frames, n_mels] so each time step has contiguous mel features.
    std::vector<float> data;
};

// Analytical Slaney-normalized mel filterbank [n_mels, n_fft/2 + 1] matching librosa.filters.mel(..., htk=False).
std::vector<float> make_slaney_mel_filterbank(int sample_rate, int n_fft, int n_mels, float f_min, float f_max);

// Computes log-mel features for 16 kHz mono PCM samples.
MelSpectrogram compute_mel_spectrogram(const float* pcm, size_t n_samples, const MelConfig& cfg);

}  // namespace tona::models::audio::dsp
