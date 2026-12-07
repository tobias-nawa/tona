// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for WAV/RIFF parsing, 16 kHz Lanczos-3 resampling, and optional ffmpeg fallback.
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <string>
#include <vector>

#include "media/audio/wav.h"
#include "testing/test_support.h"

using namespace tona::audio;

namespace {

void push_u16(std::string& s, uint16_t v) {
    s.push_back(static_cast<char>(v & 0xFFU));
    s.push_back(static_cast<char>((v >> 8) & 0xFFU));
}

void push_u32(std::string& s, uint32_t v) {
    s.push_back(static_cast<char>(v & 0xFFU));
    s.push_back(static_cast<char>((v >> 8) & 0xFFU));
    s.push_back(static_cast<char>((v >> 16) & 0xFFU));
    s.push_back(static_cast<char>((v >> 24) & 0xFFU));
}

std::string make_wav(uint16_t tag, uint16_t channels, uint32_t rate, uint16_t bits, const std::string& payload,
                     bool with_junk = false) {
    std::string body = "WAVE";
    if (with_junk) {
        body += "JUNK";
        push_u32(body, 3);  // odd size tests RIFF word-alignment padding
        body += "abc";
        body.push_back('\0');
    }
    body += "fmt ";
    const uint32_t fmt_size = (tag == 0xFFFE) ? 40 : 16;
    push_u32(body, fmt_size);
    push_u16(body, tag);
    push_u16(body, channels);
    push_u32(body, rate);
    push_u32(body, rate * channels * (bits / 8));
    push_u16(body, static_cast<uint16_t>(channels * (bits / 8)));
    push_u16(body, bits);
    if (tag == 0xFFFE) {
        push_u16(body, 22);
        push_u16(body, bits);
        push_u32(body, 0);
        push_u16(body, 1);  // PCM subformat GUID prefix
        body.append(14, '\0');
    }
    body += "data";
    push_u32(body, static_cast<uint32_t>(payload.size()));
    body += payload;

    std::string out = "RIFF";
    push_u32(out, static_cast<uint32_t>(body.size()));
    out += body;
    return out;
}

void test_pcm16_mono_and_stereo() {
    std::string mono_bytes;
    for (int16_t s : {int16_t{0}, int16_t{16384}, int16_t{-16384}, int16_t{32767}})
        push_u16(mono_bytes, static_cast<uint16_t>(s));
    const std::string wav = make_wav(1, 1, 16000, 16, mono_bytes, true);
    EXPECT(is_wav_container(wav));

    const auto decoded = decode_wav_mono(wav);
    EXPECT(decoded.ok());
    EXPECT(decoded.value.sample_rate == 16000);
    EXPECT(decoded.value.samples.size() == 4);
    EXPECT(std::abs(decoded.value.samples[0] - 0.0f) < 1e-4f);
    EXPECT(std::abs(decoded.value.samples[1] - 0.5f) < 1e-4f);
    EXPECT(std::abs(decoded.value.samples[2] + 0.5f) < 1e-4f);

    // Stereo downmix averages L and R (+0.5 and -0.5 -> 0.0; +0.5 and +0.5 -> +0.5)
    std::string stereo_bytes;
    for (int16_t s : {int16_t{16384}, int16_t{-16384}, int16_t{16384}, int16_t{16384}})
        push_u16(stereo_bytes, static_cast<uint16_t>(s));
    const auto stereo = decode_wav_mono(make_wav(1, 2, 48000, 16, stereo_bytes));
    EXPECT(stereo.ok());
    EXPECT(stereo.value.samples.size() == 2);
    EXPECT(std::abs(stereo.value.samples[0] - 0.0f) < 1e-4f);
    EXPECT(std::abs(stereo.value.samples[1] - 0.5f) < 1e-4f);
}

void test_other_bit_depths_and_extensible() {
    // 8-bit unsigned PCM
    std::string pcm8;
    pcm8.push_back(static_cast<char>(128));
    pcm8.push_back(static_cast<char>(192));
    const auto d8 = decode_wav_mono(make_wav(1, 1, 16000, 8, pcm8));
    EXPECT(d8.ok() && d8.value.samples.size() == 2);
    EXPECT(std::abs(d8.value.samples[0] - 0.0f) < 1e-4f);
    EXPECT(std::abs(d8.value.samples[1] - 0.5f) < 1e-4f);

    // 24-bit signed PCM (+4194304 = +0.5, -4194304 = -0.5)
    std::string pcm24;
    for (int32_t v : {4194304, -4194304}) {
        const auto u = static_cast<uint32_t>(v);
        pcm24.push_back(static_cast<char>(u & 0xFFU));
        pcm24.push_back(static_cast<char>((u >> 8) & 0xFFU));
        pcm24.push_back(static_cast<char>((u >> 16) & 0xFFU));
    }
    const auto d24 = decode_wav_mono(make_wav(1, 1, 16000, 24, pcm24));
    EXPECT(d24.ok() && d24.value.samples.size() == 2);
    EXPECT(std::abs(d24.value.samples[0] - 0.5f) < 1e-4f);
    EXPECT(std::abs(d24.value.samples[1] + 0.5f) < 1e-4f);

    // 32-bit signed PCM
    std::string pcm32;
    push_u32(pcm32, static_cast<uint32_t>(1073741824));
    const auto d32 = decode_wav_mono(make_wav(1, 1, 16000, 32, pcm32));
    EXPECT(d32.ok() && std::abs(d32.value.samples[0] - 0.5f) < 1e-4f);

    // 32-bit IEEE float (clamped if > 1.0)
    std::string flt(8, '\0');
    const float vals[2] = {0.25f, 2.5f};
    std::memcpy(flt.data(), vals, sizeof(vals));
    const auto df = decode_wav_mono(make_wav(3, 1, 16000, 32, flt));
    EXPECT(df.ok() && std::abs(df.value.samples[0] - 0.25f) < 1e-5f);
    EXPECT(std::abs(df.value.samples[1] - 1.0f) < 1e-5f);

    // WAVE_FORMAT_EXTENSIBLE (0xFFFE)
    std::string ext_pcm;
    push_u16(ext_pcm, static_cast<uint16_t>(16384));
    const auto de = decode_wav_mono(make_wav(0xFFFE, 1, 16000, 16, ext_pcm));
    EXPECT(de.ok() && std::abs(de.value.samples[0] - 0.5f) < 1e-4f);
}

void test_resample_sine_48k_to_16k() {
    constexpr int kSrcRate = 48000;
    constexpr int kDstRate = 16000;
    constexpr double kFreq = 440.0;
    std::vector<float> in(kSrcRate / 4);  // 250 ms
    for (size_t i = 0; i < in.size(); i++) {
        in[i] = static_cast<float>(std::sin(2.0 * std::numbers::pi * kFreq * static_cast<double>(i) / kSrcRate));
    }
    const auto out = resample_mono(in, kSrcRate, kDstRate);
    EXPECT(out.size() == kDstRate / 4);
    // Interior samples should match the analytical 440 Hz sine closely.
    double max_err = 0.0;
    for (size_t i = 32; i + 32 < out.size(); i++) {
        const double t = (static_cast<double>(i) + 0.5) / kDstRate - 0.5 / kSrcRate;
        const double expected = std::sin(2.0 * std::numbers::pi * kFreq * t);
        max_err = std::max(max_err, std::abs(static_cast<double>(out[i]) - expected));
    }
    EXPECT(max_err < 0.02);

    // Identity and upsample paths
    EXPECT(resample_mono(out, kDstRate, kDstRate) == out);
    EXPECT(resample_mono(out, 8000, 16000).size() == out.size() * 2);
    EXPECT(resample_mono({}, 16000, 16000).empty());
}

void test_errors_and_ffmpeg_fallback() {
    EXPECT(!is_wav_container("ID3\x04\x00\x00\x00\x00\x00\x00\x00\x00"));
    EXPECT(!decode_wav_mono("not-a-wav").ok());
    EXPECT(!decode_wav_mono(make_wav(1, 0, 16000, 16, "xx")).ok());
    EXPECT(!decode_wav_mono(make_wav(1, 1, 500, 16, "xx")).ok());
    EXPECT(!decode_wav_mono(make_wav(6, 1, 16000, 16, "xx")).ok());
    EXPECT(!decode_wav_mono(make_wav(1, 1, 16000, 16, "")).ok());
    EXPECT(!decode_audio_to_pcm16k("").ok());

    // End-to-end WAV decode + resample
    std::string payload;
    for (int i = 0; i < 480; i++) push_u16(payload, static_cast<uint16_t>(1000));
    const auto ok_wav = decode_audio_to_pcm16k(make_wav(1, 1, 48000, 16, payload), "clip.wav");
    EXPECT(ok_wav.ok() && ok_wav.value.size() == 160);

#ifndef _WIN32
    setenv("TONA_FFMPEG_BIN", "none", 1);
    const auto no_ff = decode_audio_to_pcm16k("ID3dummy-mp3-bytes", "clip.mp3");
    EXPECT(!no_ff.ok() && no_ff.error.kind == AudioErrorKind::UnsupportedFormat);
    EXPECT(no_ff.error.message.contains("ffmpeg"));

    setenv("TONA_FFMPEG_BIN", "tona-nonexistent-ffmpeg-binary-xyz", 1);
    const auto missing_ff = decode_audio_to_pcm16k("ID3dummy-mp3-bytes", "clip.mp3");
    EXPECT(!missing_ff.ok() && missing_ff.error.kind == AudioErrorKind::UnsupportedFormat);

    // Fake ffmpeg emitting 4 float32 samples (16 bytes) exercises POSIX fork/exec/pipe path
    const tona::test::TempDir tmp("audio-ff");
    const auto ok_script = tmp.path() / "fake_ffmpeg_ok.sh";
    {
        std::ofstream f(ok_script);
        f << "#!/bin/sh\nprintf '\\000\\000\\000\\000\\000\\000\\000\\077\\000\\000\\000\\000\\000\\000\\000\\077'\n";
    }
    std::filesystem::permissions(ok_script, std::filesystem::perms::owner_all);
    setenv("TONA_FFMPEG_BIN", ok_script.c_str(), 1);
    const auto ff_ok = decode_audio_to_pcm16k("ID3dummy-mp3-bytes", "clip.mp3");
    EXPECT(ff_ok.ok() && ff_ok.value.size() == 4);

    // Failing ffmpeg returns InvalidInput
    const auto fail_script = tmp.path() / "fake_ffmpeg_fail.sh";
    {
        std::ofstream f(fail_script);
        f << "#!/bin/sh\nexit 1\n";
    }
    std::filesystem::permissions(fail_script, std::filesystem::perms::owner_all);
    setenv("TONA_FFMPEG_BIN", fail_script.c_str(), 1);
    const auto ff_fail = decode_audio_to_pcm16k("ID3dummy-mp3-bytes", "clip.mp3");
    EXPECT(!ff_fail.ok() && ff_fail.error.kind == AudioErrorKind::InvalidInput);
    unsetenv("TONA_FFMPEG_BIN");
#endif
}

}  // namespace

int main() {
    return tona::test::run("test_audio_wav", [] {
        test_pcm16_mono_and_stereo();
        test_other_bit_depths_and_extensible();
        test_resample_sine_48k_to_16k();
        test_errors_and_ffmpeg_fallback();
    });
}
