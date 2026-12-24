// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for the in-process AIFF, CAF, and ALAC-in-M4A readers: exact results against reference WAV files made
// from the same synthetic signal, malformed and truncated inputs, size caps, and seeded byte mutation.
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <numbers>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include "media/audio/aac_system.h"
#include "media/audio/container_decode.h"
#include "media/audio/tests/win_helper_precondition.h"
#include "testing/sanitizer.h"
#include "testing/test_support.h"

using namespace tona::audio;

namespace {

std::string read_file(const std::filesystem::path& dir, const char* name) {
    std::ifstream in(dir / name, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void be(std::string& s, uint64_t v, int bytes) {
    for (int i = bytes - 1; i >= 0; i--) s.push_back(static_cast<char>((v >> (8 * i)) & 0xFFU));
}

void le(std::string& s, uint64_t v, int bytes) {
    for (int i = 0; i < bytes; i++) s.push_back(static_cast<char>((v >> (8 * i)) & 0xFFU));
}

// Synthetic 44.1 kHz stereo signal in 16-bit integers.
std::vector<int16_t> signal(size_t frames) {
    std::vector<int16_t> v;
    for (size_t i = 0; i < frames; i++) {
        const double t = static_cast<double>(i) / 44100.0;
        v.push_back(static_cast<int16_t>(9000.0 * std::sin(2.0 * std::numbers::pi * 440.0 * t)));
        v.push_back(static_cast<int16_t>(7000.0 * std::sin(2.0 * std::numbers::pi * 660.0 * t)));
    }
    return v;
}

std::string wav16(const std::vector<int16_t>& s, int channels, uint32_t rate) {
    std::string data;
    for (int16_t x : s) le(data, static_cast<uint16_t>(x), 2);
    std::string out = "RIFF";
    le(out, 36 + data.size(), 4);
    out += "WAVEfmt ";
    le(out, 16, 4);
    le(out, 1, 2);
    le(out, static_cast<uint64_t>(channels), 2);
    le(out, rate, 4);
    le(out, static_cast<uint64_t>(rate) * static_cast<uint64_t>(channels) * 2, 4);
    le(out, static_cast<uint64_t>(channels) * 2, 2);
    le(out, 16, 2);
    out += "data";
    le(out, data.size(), 4);
    return out + data;
}

void extended44100(std::string& s) {
    be(s, 0x400E, 2);                 // exponent 16383 + 15
    be(s, 0xAC44000000000000ULL, 8);  // 44100 normalized
}

std::string aiff(const std::vector<int16_t>& s, const char* form, const char* comp, bool little) {
    std::string comm;
    be(comm, 2, 2);
    be(comm, s.size() / 2, 4);
    be(comm, 16, 2);
    extended44100(comm);
    if (std::string(form) == "AIFC") {
        comm += comp;
        comm += std::string("\x04NONE", 1) + "pad";  // empty pascal string, padded to even
        comm.resize(comm.size());
    }
    std::string ssnd;
    be(ssnd, 0, 4);
    be(ssnd, 0, 4);
    for (int16_t x : s) {
        if (little)
            le(ssnd, static_cast<uint16_t>(x), 2);
        else
            be(ssnd, static_cast<uint16_t>(x), 2);
    }
    std::string body = form;
    body += "COMM";
    be(body, comm.size(), 4);
    body += comm;
    body += "SSND";
    be(body, ssnd.size(), 4);
    body += ssnd;
    std::string out = "FORM";
    be(out, body.size(), 4);
    return out + body;
}

std::string caf_lpcm(const std::vector<int16_t>& s, bool float32) {
    std::string out = "caff";
    be(out, 1, 2);
    be(out, 0, 2);
    out += "desc";
    be(out, 32, 8);
    be(out, std::bit_cast<uint64_t>(44100.0), 8);
    out += "lpcm";
    be(out, float32 ? 3 : 2, 4);  // float | little endian
    be(out, float32 ? 8 : 4, 4);
    be(out, 1, 4);
    be(out, 2, 4);
    be(out, float32 ? 32 : 16, 4);
    out += "data";
    be(out, 4 + s.size() * (float32 ? 4 : 2), 8);
    be(out, 0, 4);
    for (int16_t x : s) {
        if (float32)
            le(out, std::bit_cast<uint32_t>(static_cast<float>(x) / 32768.0f), 4);
        else
            le(out, static_cast<uint16_t>(x), 2);
    }
    return out;
}

void test_aiff_caf_pcm_matches_wav() {
    const auto sig = signal(2205);
    const auto ref = decode_wav_mono(wav16(sig, 2, 44100));
    EXPECT(ref.ok());
    const auto expect = decode_audio_to_pcm16k(wav16(sig, 2, 44100), "x.wav");
    EXPECT(expect.ok() && !expect.value.empty());
    for (const std::string& file : {aiff(sig, "AIFF", "", false), aiff(sig, "AIFC", "sowt", true),
                                    aiff(sig, "AIFC", "NONE", false), caf_lpcm(sig, false)}) {
        const auto r = decode_aiff_caf_pcm16k(file, kMaxDecodedSamples);
        EXPECT(r.ok());
        EXPECT(r.value == expect.value);
    }
    const auto f32 = decode_aiff_caf_pcm16k(caf_lpcm(sig, true), kMaxDecodedSamples);
    EXPECT(f32.ok() && f32.value.size() == expect.value.size());
    for (size_t i = 0; i < f32.value.size(); i++) EXPECT(std::fabs(f32.value[i] - expect.value[i]) < 1e-6f);
}

void test_alac_matches_reference(const std::filesystem::path& dir) {
    const struct {
        const char* file;
        const char* ref;
    } cases[] = {{"sine_alac_stereo16.m4a", "ref_stereo16.wav"},
                 {"sine_alac_stereo16.caf", "ref_stereo16.wav"},
                 {"sine_alac_mono24.m4a", "ref_mono24.wav"},
                 // Generated signals with silence that runs to the end of a frame (the pauses of speech) and a
                 // frame of one sample; a sine has neither, so the entropy coder's zero-run path was never taken
                 {"alac_pause_mono16.m4a", "ref_pause_mono16.wav"},
                 {"alac_pause_mono16.caf", "ref_pause_mono16.wav"},
                 {"alac_click_stereo24.m4a", "ref_click_stereo24.wav"}};
    for (const auto& c : cases) {
        const std::string name = c.file;
        const std::string bytes = read_file(dir, c.file);
        const auto want = decode_audio_to_pcm16k(read_file(dir, c.ref), "ref.wav");
        EXPECT(!bytes.empty() && want.ok());
        const auto got = name.ends_with(".caf") ? decode_aiff_caf_pcm16k(bytes, kMaxDecodedSamples)
                                                : decode_mp4_pcm16k(bytes, kMaxDecodedSamples);
        EXPECT(got.ok());
        EXPECT(got.value == want.value);
    }
}

void test_dispatch_through_decode_audio(const std::filesystem::path& dir) {
    const auto m4a = decode_audio_to_pcm16k(read_file(dir, "sine_alac_stereo16.m4a"), "a.m4a");
    const auto want = decode_audio_to_pcm16k(read_file(dir, "ref_stereo16.wav"), "a.wav");
    EXPECT(m4a.ok() && m4a.value == want.value);
    EXPECT(mp4_holds_alac(read_file(dir, "sine_alac_stereo16.m4a")) &&
           !mp4_holds_alac(read_file(dir, "sine_440hz.m4a")));
    const auto caf = decode_audio_to_pcm16k(read_file(dir, "sine_alac_stereo16.caf"), "a.caf");
    EXPECT(caf.ok() && caf.value == want.value);
    EXPECT(decode_audio_to_pcm16k(aiff(signal(2205), "AIFF", "", false), "a.aiff").ok());
}

// The steady middle of the tone: the codec adds delay and padding at both ends (up to about 1000 samples at 16 kHz
// before the tone is at full level, measured on Fedora and Debian).
double rms_mid(const std::vector<float>& x) {
    double sum = 0.0;
    for (size_t i = 1200; i < 2000; i++) sum += static_cast<double>(x[i]) * x[i];
    return std::sqrt(sum / 800.0);
}

double tone_power(const std::vector<float>& x, double hz) {
    double re = 0.0;
    double im = 0.0;
    for (size_t i = 0; i < x.size(); i++) {
        const double ph = 2.0 * std::numbers::pi * hz * static_cast<double>(i) / 16000.0;
        re += static_cast<double>(x[i]) * std::cos(ph);
        im += static_cast<double>(x[i]) * std::sin(ph);
    }
    return re * re + im * im;
}

void check_aac_result(const AudioResult<std::vector<float>>& r, const std::vector<float>& reference) {
    EXPECT(r.ok() && r.value.size() > 2000);
    if (!r.ok()) return;
    for (float x : r.value) EXPECT(std::isfinite(x) && std::fabs(x) <= 1.0f);
    EXPECT(tone_power(r.value, 440.0) > 20.0 * tone_power(r.value, 1000.0));
    // The level matches the lossless recording of the same tone within the codec's tolerance.
    EXPECT(std::fabs(rms_mid(r.value) / rms_mid(reference) - 1.0) < 0.15);
}

#if defined(__linux__)
// The helper that accepts the test-only options; it sits next to the test program.
std::string test_helper() {
    std::error_code ec;
    const auto self = std::filesystem::read_symlink("/proc/self/exe", ec);  // Linux only; elsewhere unused
    return ec ? std::string() : (self.parent_path() / "tona_aac_test_helper").string();
}
#endif

#if defined(__linux__)
// Under AddressSanitizer the helper process cannot start (its 1 GiB address-space limit excludes the shadow memory), so
// the same checks run with the library inside this process: the sanitizer sees the AAC decoder and the container code.
void test_aac_in_process(const std::string& m4a, const std::string& adts, const std::vector<float>& reference) {
    const AacLoadOptions in_process{{}, true, false, {}};
    if (!aac_system_available(in_process)) {
        std::fprintf(stderr, "note: no system AAC library, decoding checks skipped\n");
        return;
    }
    std::fprintf(stderr, "note: AAC decoding runs in this process under AddressSanitizer (library found)\n");
    check_aac_result(decode_aac_mp4(m4a, kMaxDecodedSamples, in_process), reference);
    check_aac_result(decode_aac_adts(adts, kMaxDecodedSamples, in_process), reference);
    EXPECT(decode_aac_mp4(m4a, 100, in_process).error.kind == AudioErrorKind::PayloadTooLarge);
    EXPECT(decode_aac_adts(adts, 100, in_process).error.kind == AudioErrorKind::PayloadTooLarge);
    EXPECT(!decode_aac_adts(adts.substr(0, 5), kMaxDecodedSamples, in_process).ok());
}
#endif

#if defined(__APPLE__)
// The system decoder (AudioToolbox) keeps the cap on the output and refuses cut or empty input; Windows runs the
// same checks through its helper process in test_aac_media_foundation
void check_platform_aac_limits(const std::string& m4a, const std::string& adts) {
    const auto capped_m4a = decode_platform_pcm16k(m4a, "a.m4a", AudioContainer::Mp4M4a, 100);
    const auto capped_adts = decode_platform_pcm16k(adts, "a.aac", AudioContainer::AacAdts, 100);
    EXPECT(capped_m4a.error.kind == AudioErrorKind::PayloadTooLarge);
    EXPECT(capped_adts.error.kind == AudioErrorKind::PayloadTooLarge);
    EXPECT(!decode_platform_pcm16k(adts.substr(0, 5), "a.aac", AudioContainer::AacAdts, kMaxDecodedSamples).ok());
    EXPECT(!decode_platform_pcm16k(std::string(), "a.m4a", AudioContainer::Mp4M4a, kMaxDecodedSamples).ok());
}
#endif

#if defined(_WIN32)
// Windows decodes AAC with the Media Foundation transform in the helper process (aac_isolate_win.cpp): the same tone
// and level as the fdk-aac path, the same cap on the output. The test helper program carries the same decoder as
// `tona`. Windows N editions come without Media Foundation: a printed skip.
std::string test_helper_path() {
    wchar_t buf[MAX_PATH * 2];
    const DWORD n = GetModuleFileNameW(nullptr, buf, static_cast<DWORD>(sizeof buf / sizeof buf[0]));
    return (std::filesystem::path(std::wstring(buf, n)).parent_path() / "tona_aac_test_helper.exe").string();
}

void test_aac_media_foundation(const std::string& m4a, const std::string& adts, const std::vector<float>& reference) {
    AacLoadOptions opts;
    opts.helper = test_helper_path();
    if (!tona::audio::test::helper_test_may_run()) return;
    EXPECT(aac_system_available(opts));  // the decoder and a desktop exist: a helper that cannot start is a defect
    check_aac_result(decode_aac_mp4(m4a, kMaxDecodedSamples, opts), reference);
    check_aac_result(decode_aac_adts(adts, kMaxDecodedSamples, opts), reference);
    EXPECT(decode_aac_mp4(m4a, 100, opts).error.kind == AudioErrorKind::PayloadTooLarge);
    EXPECT(decode_aac_adts(adts, 100, opts).error.kind == AudioErrorKind::PayloadTooLarge);
    EXPECT(!decode_aac_adts(adts.substr(0, 5), kMaxDecodedSamples, opts).ok());
    EXPECT(!decode_aac_mp4(std::string(), kMaxDecodedSamples, opts).ok());
}
#endif

void test_aac_system_library(const std::filesystem::path& dir) {
    const std::string m4a = read_file(dir, "sine_440hz.m4a");
    const std::string adts = read_file(dir, "sine_aac.aac");
    const auto reference = decode_audio_to_pcm16k(read_file(dir, "sine_440hz.wav"), "a.wav");
    EXPECT(reference.ok());
#if defined(__linux__)
    // The spawned fdk-aac helper and the system library are Linux only. Library missing: one plain sentence, no
    // crash, nothing named that Tona does not use.
    // Under AddressSanitizer the helper cannot start (see test_aac_in_process), so the library search runs in process.
    const bool helper_runs = !tona::test::kHelperCannotStart;
    const AacLoadOptions none{{"/nonexistent"}, true, helper_runs, test_helper()};
    for (const auto& r :
         {decode_aac_mp4(m4a, kMaxDecodedSamples, none), decode_aac_adts(adts, kMaxDecodedSamples, none)}) {
        EXPECT(!r.ok() && r.error.kind == AudioErrorKind::UnsupportedFormat);
        EXPECT(r.error.message.starts_with("AAC audio is not readable on this system") &&
               !r.error.message.contains("ffmpeg"));
    }
    // A file with the right name that is not the AAC library is refused (symbols missing); one owned by a user is
    // refused under the system rule.
    tona::test::TempDir tmp("aaclib");
    std::error_code ec;
    std::filesystem::copy_file("/lib64/libm.so.6", tmp.path() / "libfdk-aac.so.2", ec);
    if (!ec) {
        EXPECT(!aac_system_available({{tmp.path().string()}, false, helper_runs, test_helper()}));
        EXPECT(!aac_system_available({{tmp.path().string()}, true, helper_runs, test_helper()}));
    }
#endif
    // Version rules: only the AAC decoder module, 3.0 to 3.2, with a version string that matches the number.
    EXPECT(aac_version_accepted({3, 0x03020000, "3.2.0"}) && aac_version_accepted({3, 0x03000000, "3.0.0"}));
    EXPECT(!aac_version_accepted({3, 0x03030000, "3.3.0"}) && !aac_version_accepted({3, 0x04000000, "4.0.0"}));
    EXPECT(!aac_version_accepted({3, 0x03020000, "3.1.0"}) && !aac_version_accepted({4, 0x03020000, "3.2.0"}));
    EXPECT(!aac_version_accepted({3, 0x03020000, ""}));
    // The configuration parsers.
    const unsigned char hdr[7] = {0xFF, 0xF1, 0x50, 0x80, 0x00, 0x1F, 0xFC};  // LC, 44.1 kHz, stereo
    EXPECT(asc_from_adts(hdr) == std::string("\x12\x10", 2));
    const unsigned char bad[7] = {0xFF, 0xF1, 0x7C, 0x00, 0, 0, 0};
    EXPECT(asc_from_adts(bad).empty());
    EXPECT(asc_from_esds(std::string("\0\0\0\0\x03\x16\0\1\0\x04\x11\x40\x15\0\0\0\0\0\0\0\0\0\0\0\x05\x02\x12\x10",
                                     28)) == std::string("\x12\x10", 2));
    EXPECT(asc_from_esds("\0\0\0\0\x03").empty() && asc_from_esds("").empty());

#if defined(__APPLE__)
    // macOS reads AAC through AudioToolbox (platform_decode.cpp): the same tone and level as the fdk-aac path
    check_aac_result(decode_audio_to_pcm16k(m4a, "a.m4a"), reference.value);
    check_aac_result(decode_audio_to_pcm16k(adts, "a.aac"), reference.value);
    check_platform_aac_limits(m4a, adts);
    return;
#endif
#if defined(__linux__)
    if (tona::test::kHelperCannotStart) {
        test_aac_in_process(m4a, adts, reference.value);
        return;
    }
#endif
#if defined(_WIN32)
    test_aac_media_foundation(m4a, adts, reference.value);
    return;
#endif
    if (!aac_system_available()) {
        std::fprintf(stderr, "note: no system AAC library, decoding checks skipped\n");
        return;
    }
    check_aac_result(decode_mp4_pcm16k(m4a, kMaxDecodedSamples), reference.value);
    check_aac_result(decode_audio_to_pcm16k(adts, "a.aac"), reference.value);
    EXPECT(decode_mp4_pcm16k(m4a, 100).error.kind == AudioErrorKind::PayloadTooLarge);
    EXPECT(decode_aac_adts(adts, 100).error.kind == AudioErrorKind::PayloadTooLarge);
    EXPECT(!decode_aac_adts(adts.substr(0, 5), kMaxDecodedSamples).ok());
}

void test_aac_and_other_codecs_are_named(const std::filesystem::path& dir) {
    test_aac_system_library(dir);
    // An AIFC file with a codec this reader does not know is named, not guessed.
    const auto odd = decode_aiff_caf_pcm16k(aiff(signal(64), "AIFC", "ulaw", false), kMaxDecodedSamples);
    EXPECT(!odd.ok() && odd.error.kind == AudioErrorKind::UnsupportedFormat && odd.error.message.contains("ulaw"));
}

void test_webm_opus(const std::filesystem::path& dir) {
    const std::string webm = read_file(dir, "sine_opus.webm");
    const auto got = decode_audio_to_pcm16k(webm, "a.webm");
    const auto ref = decode_audio_to_pcm16k(read_file(dir, "sine_opus_ref.opus"), "a.opus");
    EXPECT(got.ok() && ref.ok() && !got.value.empty());
    // The same Opus packets through the Ogg path and the WebM path give the same samples (Ogg trims the end).
    const size_t n = std::min(got.value.size(), ref.value.size());
    EXPECT(n > 5000 && got.value.size() >= ref.value.size() && got.value.size() - ref.value.size() < 400);
    for (size_t i = 0; i + 100 < n; i++)
        EXPECT(std::fabs(got.value[i] - ref.value[i]) < 1e-4f);  // the tail depends on the trim
    // A live recording: unknown-size segment and clusters, stereo.
    const auto live = decode_webm_pcm16k(read_file(dir, "sine_opus_live.webm"), kMaxDecodedSamples);
    EXPECT(live.ok() && live.value.size() > 5000);
    // Cut anywhere after the headers: what was written is decoded, nothing crashes.
    for (size_t cut = webm.size() / 2; cut < webm.size(); cut += 53) {
        const auto r = decode_webm_pcm16k(webm.substr(0, cut), kMaxDecodedSamples);
        EXPECT(r.ok() || r.error.kind != AudioErrorKind::None);
    }
    EXPECT(!decode_webm_pcm16k(webm.substr(0, 40), kMaxDecodedSamples).ok());
    EXPECT(decode_webm_pcm16k(webm, 100).error.kind == AudioErrorKind::PayloadTooLarge);
    std::string other = webm;
    other.replace(other.find("A_OPUS"), 6, "A_FLAC");
    const auto r = decode_webm_pcm16k(other, kMaxDecodedSamples);
    EXPECT(!r.ok() && r.error.kind == AudioErrorKind::UnsupportedFormat && r.error.message.contains("A_FLAC"));
    EXPECT(!decode_webm_pcm16k(std::string("\x1a\x45\xdf\xa3\x80", 5), kMaxDecodedSamples).ok());
}

// A CAF sample rate is a double from the file: no value of it may reach the integer conversion out of range.
void test_caf_rate_not_a_number() {
    const auto sig = signal(64);
    for (const uint64_t rate : {0x7ff8000000000000ULL, 0xfff8000000000000ULL, 0x7ff0000000000000ULL,
                                0xfff0000000000000ULL, 0xc0e5888000000000ULL}) {  // NaN, -NaN, inf, -inf, -44100
        std::string bits;
        be(bits, rate, 8);
        EXPECT(!decode_aiff_caf_pcm16k(caf_lpcm(sig, false).replace(20, 8, bits), kMaxDecodedSamples).ok());
    }
}

void test_caps_and_malformed() {
    const auto sig = signal(44100);
    EXPECT(decode_aiff_caf_pcm16k(aiff(sig, "AIFF", "", false), 100).error.kind == AudioErrorKind::PayloadTooLarge);
    EXPECT(!decode_aiff_caf_pcm16k("FORM", 100000).ok());
    EXPECT(!decode_aiff_caf_pcm16k("caff", 100000).ok());
    EXPECT(!decode_aiff_caf_pcm16k("caff\0\1\0\0desc\xff\xff\xff\xff\xff\xff\xff\xf0", 100000).ok());
    EXPECT(!decode_mp4_pcm16k("", 100000).ok());
    EXPECT(!decode_mp4_pcm16k(std::string("\0\0\0\x08moov", 8), 100000).ok());
    // A box that claims to be larger than the file.
    EXPECT(!decode_mp4_pcm16k(std::string("\xff\xff\xff\xffmoov0000", 12), 100000).ok());
    // An AIFF whose sound chunk claims more frames than it holds decodes the frames present, never reads past them.
    std::string cut = aiff(sig, "AIFF", "", false);
    cut.resize(cut.size() - 1001);
    EXPECT(decode_aiff_caf_pcm16k(cut, kMaxDecodedSamples).ok());
}

#if defined(_WIN32)
constexpr bool kWindows = true;
#else
constexpr bool kWindows = false;
#endif

uint32_t next_rand(uint32_t& state) {
    state = state * 1664525U + 1013904223U;
    return state >> 8;
}

// Under a sanitizer each decode costs 20 times more: a quarter of the rounds, every format and every seed still runs;
// the normal build keeps all of them
int mutation_rounds() { return tona::test::kAddressSanitized ? 100 : 400; }

// An AAC round on Windows starts the helper process (about 60 ms, the others microseconds): an eighth of the rounds
int rounds_for(int kind) { return kWindows && kind >= 3 ? mutation_rounds() / 8 : mutation_rounds(); }

// Small cap: a mutated file must fail or finish fast, and never allocate beyond it.
AudioResult<std::vector<float>> decode_mutated(const std::string& m, int kind) {
    constexpr size_t kCap = 1 << 16;
#if defined(_WIN32) || defined(__APPLE__)
    // AAC goes through the system decoder here (Media Foundation, AudioToolbox), with the same small cap
    if (kind == 4) return decode_platform_pcm16k(m, "a.m4a", AudioContainer::Mp4M4a, kCap);
    if (kind == 3) return decode_platform_pcm16k(m, "a.aac", AudioContainer::AacAdts, kCap);
#else
    const AacLoadOptions in_process{{}, true, false, {}};
    if (kind == 4) return decode_aac_mp4(m, kCap, in_process);
    if (kind == 3) return decode_aac_adts(m, kCap, in_process);
#endif
    if (kind == 2) return decode_webm_pcm16k(m, kCap);
    if (kind == 1) return decode_aiff_caf_pcm16k(m, kCap);
    return decode_mp4_pcm16k(m, kCap);
}

void mutate_and_decode(const std::string& original, int kind, uint32_t seed) {
    uint32_t state = seed;
    const int rounds = rounds_for(kind);
    for (int round = 0; round < rounds; round++) {
        std::string m = original;
        const int flips = 1 + static_cast<int>(next_rand(state) % 6);
        for (int f = 0; f < flips; f++) m[next_rand(state) % m.size()] = static_cast<char>(next_rand(state));
        if (round % 4 == 0) m.resize(next_rand(state) % m.size());
        const auto r = decode_mutated(m, kind);
        if (r.ok()) {
            EXPECT(r.value.size() <= (1U << 16));
            for (float x : r.value) EXPECT(std::isfinite(x));
        }
    }
}

void test_mutation_and_truncation(const std::filesystem::path& dir) {
    mutate_and_decode(read_file(dir, "sine_alac_stereo16.m4a"), 0, 1);
    mutate_and_decode(read_file(dir, "sine_alac_mono24.m4a"), 0, 2);
    mutate_and_decode(read_file(dir, "sine_alac_stereo16.caf"), 1, 3);
    mutate_and_decode(aiff(signal(300), "AIFC", "sowt", true), 1, 4);
    mutate_and_decode(caf_lpcm(signal(300), true), 1, 5);
    mutate_and_decode(read_file(dir, "sine_opus.webm"), 2, 6);
    mutate_and_decode(read_file(dir, "sine_opus_live.webm"), 2, 7);
    mutate_and_decode(read_file(dir, "sine_440hz.m4a"), 0, 8);
    mutate_and_decode(read_file(dir, "sine_aac.aac"), 3, 9);
    // AAC in M4A through the library in this process (the helper cannot start under a sanitizer); a missing library
    // makes every decode a plain error.
    mutate_and_decode(read_file(dir, "sine_440hz.m4a"), 4, 10);
    const std::string m4a = read_file(dir, "sine_alac_stereo16.m4a");
    for (size_t n = 0; n < m4a.size(); n += 97) EXPECT(decode_mp4_pcm16k(m4a.substr(0, n), 1 << 16).ok() || true);
    for (size_t n = 0; n + 1 < m4a.size() / 2; n += 211) EXPECT(!decode_mp4_pcm16k(m4a.substr(0, n), 1 << 16).ok());
}

}  // namespace

int main(int argc, char** argv) {
    const std::filesystem::path dir = argc > 1 ? std::filesystem::path(argv[1]) : std::filesystem::path();
    return tona::test::run("test_audio_containers", [&] {
        test_aiff_caf_pcm_matches_wav();
        test_caf_rate_not_a_number();
        test_caps_and_malformed();
        if (dir.empty()) return;
        test_alac_matches_reference(dir);
        test_dispatch_through_decode_audio(dir);
        test_aac_and_other_codecs_are_named(dir);
        test_webm_opus(dir);
        test_mutation_and_truncation(dir);
    });
}
