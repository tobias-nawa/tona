// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/audio/dsp/fft.h"

#include <cmath>
#include <stdexcept>

namespace tona::models::audio::dsp {

namespace {

constexpr double kTwoPi = 6.283185307179586476925286766559;

bool is_power_of_two(int n) { return n > 0 && (n & (n - 1)) == 0; }

}  // namespace

FftPlan::FftPlan(int n_fft) : n_(n_fft) {
    if (!is_power_of_two(n_fft) || n_fft < 2) {
        throw std::invalid_argument("FftPlan: n_fft must be a power of two >= 2");
    }
    int tmp = n_fft;
    while (tmp > 1) {
        ++log2_n_;
        tmp >>= 1;
    }
    bitrev_.resize(static_cast<size_t>(n_));
    for (int i = 0; i < n_; ++i) {
        int rev = 0;
        int x = i;
        for (int b = 0; b < log2_n_; ++b) {
            rev = (rev << 1) | (x & 1);
            x >>= 1;
        }
        bitrev_[static_cast<size_t>(i)] = rev;
    }
    // Precompute twiddles for all stages concatenated: stage len=2, 4, ..., n_ uses len/2 entries.
    twiddle_cos_.resize(static_cast<size_t>(n_));
    twiddle_sin_.resize(static_cast<size_t>(n_));
    size_t offset = 0;
    for (int half = 1; half < n_; half <<= 1) {
        const double step = -kTwoPi / static_cast<double>(half * 2);
        for (int k = 0; k < half; ++k) {
            const double angle = step * static_cast<double>(k);
            twiddle_cos_[offset + static_cast<size_t>(k)] = static_cast<float>(std::cos(angle));
            twiddle_sin_[offset + static_cast<size_t>(k)] = static_cast<float>(std::sin(angle));
        }
        offset += static_cast<size_t>(half);
    }
}

void FftPlan::fft_complex(float* re, float* im) const {
    for (int i = 0; i < n_; ++i) {
        const int j = bitrev_[static_cast<size_t>(i)];
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    size_t tw_off = 0;
    for (int half = 1; half < n_; half <<= 1) {
        const int step = half << 1;
        const float* tc = twiddle_cos_.data() + tw_off;
        const float* ts = twiddle_sin_.data() + tw_off;
        for (int base = 0; base < n_; base += step) {
            for (int k = 0; k < half; ++k) {
                const int i0 = base + k;
                const int i1 = i0 + half;
                const float wr = tc[k];
                const float wi = ts[k];
                const float tr = wr * re[i1] - wi * im[i1];
                const float ti = wr * im[i1] + wi * re[i1];
                re[i1] = re[i0] - tr;
                im[i1] = im[i0] - ti;
                re[i0] += tr;
                im[i0] += ti;
            }
        }
        tw_off += static_cast<size_t>(half);
    }
}

void FftPlan::rfft_power(const float* in, float* power_out, std::vector<float>& scratch_re,
                         std::vector<float>& scratch_im) const {
    const size_t n = static_cast<size_t>(n_);
    if (scratch_re.size() < n) scratch_re.resize(n);
    if (scratch_im.size() < n) scratch_im.resize(n);
    for (int i = 0; i < n_; ++i) {
        scratch_re[static_cast<size_t>(i)] = in[i];
        scratch_im[static_cast<size_t>(i)] = 0.0f;
    }
    fft_complex(scratch_re.data(), scratch_im.data());
    const int n_bins = n_ / 2 + 1;
    for (int k = 0; k < n_bins; ++k) {
        const float r = scratch_re[static_cast<size_t>(k)];
        const float m = scratch_im[static_cast<size_t>(k)];
        power_out[k] = r * r + m * m;
    }
}

std::vector<float> make_hann_window(int win_len, bool periodic) {
    if (win_len <= 0) throw std::invalid_argument("make_hann_window: win_len must be > 0");
    std::vector<float> w(static_cast<size_t>(win_len), 1.0f);
    if (win_len == 1) return w;
    const double denom = static_cast<double>(periodic ? win_len : (win_len - 1));
    for (int i = 0; i < win_len; ++i) {
        w[static_cast<size_t>(i)] = static_cast<float>(0.5 * (1.0 - std::cos(kTwoPi * static_cast<double>(i) / denom)));
    }
    return w;
}

std::vector<float> center_pad_window(const std::vector<float>& window, int n_fft) {
    if (static_cast<int>(window.size()) > n_fft) {
        throw std::invalid_argument("center_pad_window: window length exceeds n_fft");
    }
    std::vector<float> out(static_cast<size_t>(n_fft), 0.0f);
    const int left = (n_fft - static_cast<int>(window.size())) / 2;
    for (size_t i = 0; i < window.size(); ++i) {
        out[static_cast<size_t>(left) + i] = window[i];
    }
    return out;
}

}  // namespace tona::models::audio::dsp
