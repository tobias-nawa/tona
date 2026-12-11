// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/audio/dsp/mel.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "models/audio/dsp/fft.h"

namespace tona::models::audio::dsp {

namespace {

// Slaney mel scale constants (Malcolm Slaney, Auditory Toolbox; librosa htk=False).
constexpr double kSlaneyFSp = 200.0 / 3.0;
constexpr double kSlaneyMinLogHz = 1000.0;
constexpr double kSlaneyMinLogMel = kSlaneyMinLogHz / kSlaneyFSp;
constexpr double kSlaneyLogStep = 0.06875177742094912;  // std::log(6.4) / 27.0

double hz_to_mel_slaney(double hz) {
    if (hz < kSlaneyMinLogHz) return hz / kSlaneyFSp;
    return kSlaneyMinLogMel + std::log(hz / kSlaneyMinLogHz) / kSlaneyLogStep;
}

double mel_to_hz_slaney(double mel) {
    if (mel < kSlaneyMinLogMel) return mel * kSlaneyFSp;
    return kSlaneyMinLogHz * std::exp(kSlaneyLogStep * (mel - kSlaneyMinLogMel));
}

size_t reflect_index(int64_t idx, int64_t len) {
    if (len <= 1) return 0;
    while (idx < 0 || idx >= len) {
        if (idx < 0) idx = -idx;
        if (idx >= len) idx = 2 * (len - 1) - idx;
    }
    return static_cast<size_t>(idx);
}

inline float preemph_sample(const float* pcm, size_t idx, float pre_emphasis) {
    return idx == 0 ? pcm[0] : (pcm[idx] - pre_emphasis * pcm[idx - 1]);
}

void fill_windowed_frame(const float* pcm, size_t n_samples, int64_t frame_start, const float* window,
                         const MelConfig& cfg, float* out_frame) {
    const int64_t len = static_cast<int64_t>(n_samples);
    const int n_fft = cfg.n_fft;
    const float pre_emphasis = cfg.pre_emphasis;
    if (frame_start >= 1 && frame_start + n_fft <= len) {
        const size_t base = static_cast<size_t>(frame_start);
        for (int i = 0; i < n_fft; ++i) {
            const size_t s = base + static_cast<size_t>(i);
            out_frame[static_cast<size_t>(i)] = (pcm[s] - pre_emphasis * pcm[s - 1]) * window[static_cast<size_t>(i)];
        }
        return;
    }
    for (int i = 0; i < n_fft; ++i) {
        const int64_t s = frame_start + i;
        float val = 0.0f;
        if (s >= 0 && s < len) {
            val = preemph_sample(pcm, static_cast<size_t>(s), pre_emphasis);
        } else if (cfg.pad_mode == PadMode::Reflect && len > 1) {
            val = preemph_sample(pcm, reflect_index(s, len), pre_emphasis);
        }
        out_frame[static_cast<size_t>(i)] = val * window[static_cast<size_t>(i)];
    }
}

std::vector<float> resolve_padded_window(const MelConfig& cfg) {
    if (!cfg.custom_window.empty()) {
        if (static_cast<int>(cfg.custom_window.size()) == cfg.n_fft) return cfg.custom_window;
        return center_pad_window(cfg.custom_window, cfg.n_fft);
    }
    const bool periodic = (cfg.window_kind == WindowKind::HannPeriodic);
    return center_pad_window(make_hann_window(cfg.win_length, periodic), cfg.n_fft);
}

void normalize_per_feature(MelSpectrogram& mel, float eps) {
    if (mel.n_frames <= 0) return;
    const int t_len = mel.n_frames;
    const int n_mels = mel.n_mels;
    const double inv_t = 1.0 / static_cast<double>(t_len);
    const double inv_dof = (t_len > 1) ? (1.0 / static_cast<double>(t_len - 1)) : 0.0;
    for (int m = 0; m < n_mels; ++m) {
        double sum = 0.0;
        for (int t = 0; t < t_len; ++t) {
            sum += static_cast<double>(mel.data[static_cast<size_t>(t) * n_mels + m]);
        }
        const double mean = sum * inv_t;
        double var_sum = 0.0;
        for (int t = 0; t < t_len; ++t) {
            const double diff = static_cast<double>(mel.data[static_cast<size_t>(t) * n_mels + m]) - mean;
            var_sum += diff * diff;
        }
        const float mean_f = static_cast<float>(mean);
        const float inv_std = 1.0f / (static_cast<float>(std::sqrt(var_sum * inv_dof)) + eps);
        for (int t = 0; t < t_len; ++t) {
            float& cell = mel.data[static_cast<size_t>(t) * n_mels + m];
            cell = (cell - mean_f) * inv_std;
        }
    }
}

}  // namespace

std::vector<float> make_slaney_mel_filterbank(int sample_rate, int n_fft, int n_mels, float f_min, float f_max) {
    const int n_bins = n_fft / 2 + 1;
    std::vector<float> fb(static_cast<size_t>(n_mels) * n_bins, 0.0f);
    const double m_min = hz_to_mel_slaney(static_cast<double>(f_min));
    const double m_max = hz_to_mel_slaney(static_cast<double>(f_max));
    std::vector<double> mel_hz(static_cast<size_t>(n_mels) + 2);
    for (int i = 0; i < n_mels + 2; ++i) {
        const double frac = static_cast<double>(i) / static_cast<double>(n_mels + 1);
        mel_hz[static_cast<size_t>(i)] = mel_to_hz_slaney(m_min + frac * (m_max - m_min));
    }
    const double bin_hz = static_cast<double>(sample_rate) / static_cast<double>(n_fft);
    for (int m = 0; m < n_mels; ++m) {
        const double f_left = mel_hz[static_cast<size_t>(m)];
        const double f_center = mel_hz[static_cast<size_t>(m) + 1];
        const double f_right = mel_hz[static_cast<size_t>(m) + 2];
        const double enorm = 2.0 / std::max(f_right - f_left, 1e-12);
        const double d_lo = std::max(f_center - f_left, 1e-12);
        const double d_hi = std::max(f_right - f_center, 1e-12);
        float* row = fb.data() + static_cast<size_t>(m) * n_bins;
        for (int k = 0; k < n_bins; ++k) {
            const double f = static_cast<double>(k) * bin_hz;
            const double w = std::min((f - f_left) / d_lo, (f_right - f) / d_hi);
            if (w > 0.0) row[k] = static_cast<float>(w * enorm);
        }
    }
    return fb;
}

MelSpectrogram compute_mel_spectrogram(const float* pcm, size_t n_samples, const MelConfig& cfg) {
    if (cfg.n_fft <= 0 || cfg.hop_length <= 0 || cfg.n_mels <= 0) {
        throw std::invalid_argument("compute_mel_spectrogram: invalid MelConfig dimensions");
    }
    MelSpectrogram out;
    out.n_mels = cfg.n_mels;
    if (n_samples == 0) return out;

    const int n_bins = cfg.n_fft / 2 + 1;
    const int n_stft = static_cast<int>(n_samples / static_cast<size_t>(cfg.hop_length)) + 1;
    out.n_frames = cfg.drop_last_frame ? std::max(1, n_stft - 1) : n_stft;
    out.data.resize(static_cast<size_t>(out.n_frames) * cfg.n_mels);

    const int pad = cfg.n_fft / 2;
    const std::vector<float> window = resolve_padded_window(cfg);
    const std::vector<float> fb =
        !cfg.custom_mel_fb.empty()
            ? cfg.custom_mel_fb
            : make_slaney_mel_filterbank(cfg.sample_rate, cfg.n_fft, cfg.n_mels, cfg.f_min, cfg.f_max);
    if (static_cast<int>(fb.size()) != cfg.n_mels * n_bins) {
        throw std::invalid_argument("compute_mel_spectrogram: custom_mel_fb size mismatch");
    }

    const FftPlan plan(cfg.n_fft);
    std::vector<float> frame(static_cast<size_t>(cfg.n_fft));
    std::vector<float> power(static_cast<size_t>(n_bins));
    std::vector<float> scratch_re(static_cast<size_t>(cfg.n_fft));
    std::vector<float> scratch_im(static_cast<size_t>(cfg.n_fft));

    for (int t = 0; t < out.n_frames; ++t) {
        const int64_t frame_start = static_cast<int64_t>(t) * static_cast<int64_t>(cfg.hop_length) - pad;
        fill_windowed_frame(pcm, n_samples, frame_start, window.data(), cfg, frame.data());
        plan.rfft_power(frame.data(), power.data(), scratch_re, scratch_im);
        float* dst = out.data.data() + static_cast<size_t>(t) * cfg.n_mels;
        for (int m = 0; m < cfg.n_mels; ++m) {
            const float* w = fb.data() + static_cast<size_t>(m) * n_bins;
            float acc = 0.0f;
            for (int k = 0; k < n_bins; ++k) {
                acc += w[k] * power[static_cast<size_t>(k)];
            }
            dst[m] = std::log(acc + cfg.log_zero_guard);
        }
    }
    if (cfg.normalize == NormalizeMode::PerFeature) {
        normalize_per_feature(out, cfg.norm_eps);
    }
    return out;
}

}  // namespace tona::models::audio::dsp
