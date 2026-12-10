// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Deterministic Radix-2 FFT and Hann window helpers for native audio frontends.
#pragma once

#include <vector>

namespace tona::models::audio::dsp {

// Precomputed iterative Radix-2 FFT plan for a power-of-two transform size N.
class FftPlan {
public:
    explicit FftPlan(int n_fft);

    int size() const { return n_; }

    // Computes power spectrum |RFFT(in)|^2 of length n_/2 + 1 into power_out.
    // scratch_re and scratch_im must each have size >= n_.
    void rfft_power(const float* in, float* power_out, std::vector<float>& scratch_re,
                    std::vector<float>& scratch_im) const;

    // Full complex forward FFT in-place (re, im of length n_).
    void fft_complex(float* re, float* im) const;

private:
    int n_ = 0;
    int log2_n_ = 0;
    std::vector<int> bitrev_;
    std::vector<float> twiddle_cos_;
    std::vector<float> twiddle_sin_;
};

// Hann window of length win_len. periodic=true matches torch.hann_window(win_len, periodic=True);
// periodic=false produces a symmetric Hann window (denominator win_len - 1).
std::vector<float> make_hann_window(int win_len, bool periodic);

// Centers a window of length <= n_fft inside a zero-padded buffer of length n_fft (matching torch.stft).
std::vector<float> center_pad_window(const std::vector<float>& window, int n_fft);

}  // namespace tona::models::audio::dsp
