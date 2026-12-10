// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "models/audio/dsp/fft.h"
#include "models/audio/dsp/mel.h"
#include "models/audio/dsp/sp_decode.h"

namespace {

using namespace tona::models::audio;
using namespace tona::models::audio::dsp;

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

void test_fft_and_hann() {
    // Pure cosine at bin k=8 in N=512: power spectrum peaks strictly at bin 8 with value (N/2)^2 = 65536.
    constexpr int kN = 512;
    constexpr int kBin = 8;
    std::vector<float> sig(kN);
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    for (int i = 0; i < kN; ++i) {
        sig[static_cast<size_t>(i)] = static_cast<float>(std::cos(kTwoPi * kBin * i / kN));
    }
    const FftPlan plan(kN);
    std::vector<float> power(kN / 2 + 1), re, im;
    plan.rfft_power(sig.data(), power.data(), re, im);
    check(std::fabs(power[kBin] - 65536.0f) < 1e-1f, "FFT cosine peak power");
    for (int b = 0; b <= kN / 2; ++b) {
        if (b != kBin) check(power[static_cast<size_t>(b)] < 1e-3f, "FFT non-peak bin near zero");
    }

    const auto hp = make_hann_window(400, true);
    const auto hs = make_hann_window(400, false);
    check(hp.size() == 400 && hs.size() == 400, "Hann window sizes");
    check(std::fabs(hp[0]) < 1e-6f && std::fabs(hp[200] - 1.0f) < 1e-5f, "Periodic Hann endpoints and peak");
    check(std::fabs(hs[0]) < 1e-6f && std::fabs(hs[399]) < 1e-6f, "Symmetric Hann endpoints");

    const auto padded = center_pad_window(hp, 512);
    check(padded.size() == 512 && padded[55] == 0.0f && padded[456] == 0.0f, "Center-padded window bounds");
    check(std::fabs(padded[256] - 1.0f) < 1e-5f, "Center-padded window center peak");
}

void test_slaney_mel_and_norm() {
    const auto fb = make_slaney_mel_filterbank(16000, 512, 128, 0.0f, 8000.0f);
    check(fb.size() == size_t{128} * 257, "Slaney mel filterbank dimensions");
    for (float v : fb) check(v >= 0.0f && std::isfinite(v), "Slaney mel weights non-negative and finite");

    // 1 second of 1 kHz sine wave at 16 kHz.
    std::vector<float> pcm(16000);
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    for (size_t i = 0; i < pcm.size(); ++i) {
        pcm[i] = 0.5f * static_cast<float>(std::sin(kTwoPi * 1000.0 * static_cast<double>(i) / 16000.0));
    }

    MelConfig cfg;
    const MelSpectrogram m_norm = compute_mel_spectrogram(pcm.data(), pcm.size(), cfg);
    check(m_norm.n_frames == 100 && m_norm.n_mels == 128, "Mel shape for 1s audio (drop_last_frame=true)");
    for (int bin = 0; bin < 128; ++bin) {
        double mean = 0.0;
        for (int t = 0; t < m_norm.n_frames; ++t) mean += m_norm.data[static_cast<size_t>(t) * 128 + bin];
        mean /= m_norm.n_frames;
        check(std::fabs(mean) < 1e-4, "Per-feature normalized mel mean near zero");
    }

    // Constant pad + custom window/filterbank path (used by Cohere / Nemotron).
    cfg.pad_mode = PadMode::Constant;
    cfg.normalize = NormalizeMode::None;
    cfg.custom_window = make_hann_window(400, false);
    cfg.custom_mel_fb = fb;
    const MelSpectrogram m_raw = compute_mel_spectrogram(pcm.data(), pcm.size(), cfg);
    check(m_raw.n_frames == 100 && m_raw.n_mels == 128, "Custom window/filterbank mel shape");
    for (float v : m_raw.data) check(std::isfinite(v), "Raw log-mel finite");
}

void test_sp_decode() {
    const std::vector<std::string> vocab = {
        "<unk>", "\xE2\x96\x81Hello", "\xE2\x96\x81wor", "ld", "<0x21>", "<|nospeech|>", "<blank>",
    };
    const std::vector<TimedToken> tokens = {
        {5, 0, 1},    // special -> skipped
        {1, 2, 5},    // ▁Hello (160..400 ms)
        {2, 5, 7},    // ▁wor (400..560 ms)
        {3, 7, 10},   // ld (560..800 ms)
        {4, 10, 11},  // <0x21> = '!' (800..880 ms)
        {6, 11, 12},  // blank -> skipped
    };
    SpDecodeConfig cfg{80, 1000, 6, 0};
    std::vector<AudioWord> words;
    const std::string text = decode_sp_tokens(vocab, tokens, cfg, words);
    check(text == "Hello world!", "SentencePiece detokenized text with byte fallback");
    check(words.size() == 2, "SentencePiece word count");
    if (words.size() == 2) {
        check(words[0].text == "Hello" && words[0].start_ms == 1160 && words[0].end_ms == 1400, "Word 0 span");
        check(words[1].text == "world!" && words[1].start_ms == 1400 && words[1].end_ms == 1880, "Word 1 span");
    }
}

}  // namespace

int main() {
    test_fft_and_hann();
    test_slaney_mel_and_norm();
    test_sp_decode();
    if (g_failures > 0) {
        std::fprintf(stderr, "test_audio_dsp: %d failure(s)\n", g_failures);
        return EXIT_FAILURE;
    }
    std::printf("test_audio_dsp: ok\n");
    return EXIT_SUCCESS;
}
