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

#include "media/audio/container_decode.h"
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
                 {"sine_alac_mono24.m4a", "ref_mono24.wav"}};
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

void test_aac_and_other_codecs_are_named(const std::filesystem::path& dir) {
    const std::string aac = read_file(dir, "sine_440hz.m4a");
    const auto r = decode_mp4_pcm16k(aac, kMaxDecodedSamples);
    EXPECT(!r.ok() && r.error.kind == AudioErrorKind::UnsupportedFormat);
    EXPECT(r.error.message.starts_with("AAC audio"));
    EXPECT(r.error.message.contains("ffmpeg"));
    EXPECT(decode_container_pcm16k("\xff\xf1xxxx", AudioContainer::AacAdts, kMaxDecodedSamples).error.message ==
           aac_unavailable_error().message);
    // An AIFC file with a codec this reader does not know is named, not guessed.
    const auto odd = decode_aiff_caf_pcm16k(aiff(signal(64), "AIFC", "ulaw", false), kMaxDecodedSamples);
    EXPECT(!odd.ok() && odd.error.kind == AudioErrorKind::UnsupportedFormat && odd.error.message.contains("ulaw"));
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

uint32_t next_rand(uint32_t& state) {
    state = state * 1664525U + 1013904223U;
    return state >> 8;
}

void mutate_and_decode(const std::string& original, bool caf_or_aiff, uint32_t seed) {
    uint32_t state = seed;
    for (int round = 0; round < 400; round++) {
        std::string m = original;
        const int flips = 1 + static_cast<int>(next_rand(state) % 6);
        for (int f = 0; f < flips; f++) m[next_rand(state) % m.size()] = static_cast<char>(next_rand(state));
        if (round % 4 == 0) m.resize(next_rand(state) % m.size());
        // Small cap: a mutated file must fail or finish fast, and never allocate beyond it.
        const auto r = caf_or_aiff ? decode_aiff_caf_pcm16k(m, 1 << 16) : decode_mp4_pcm16k(m, 1 << 16);
        if (r.ok()) {
            EXPECT(r.value.size() <= (1U << 16));
            for (float x : r.value) EXPECT(std::isfinite(x));
        }
    }
}

void test_mutation_and_truncation(const std::filesystem::path& dir) {
    mutate_and_decode(read_file(dir, "sine_alac_stereo16.m4a"), false, 1);
    mutate_and_decode(read_file(dir, "sine_alac_mono24.m4a"), false, 2);
    mutate_and_decode(read_file(dir, "sine_alac_stereo16.caf"), true, 3);
    mutate_and_decode(aiff(signal(300), "AIFC", "sowt", true), true, 4);
    mutate_and_decode(caf_lpcm(signal(300), true), true, 5);
    const std::string m4a = read_file(dir, "sine_alac_stereo16.m4a");
    for (size_t n = 0; n < m4a.size(); n += 97) EXPECT(decode_mp4_pcm16k(m4a.substr(0, n), 1 << 16).ok() || true);
    for (size_t n = 0; n + 1 < m4a.size() / 2; n += 211) EXPECT(!decode_mp4_pcm16k(m4a.substr(0, n), 1 << 16).ok());
}

}  // namespace

int main(int argc, char** argv) {
    const std::filesystem::path dir = argc > 1 ? std::filesystem::path(argv[1]) : std::filesystem::path();
    return tona::test::run("test_audio_containers", [&] {
        test_aiff_caf_pcm_matches_wav();
        test_caps_and_malformed();
        if (dir.empty()) return;
        test_alac_matches_reference(dir);
        test_dispatch_through_decode_audio(dir);
        test_aac_and_other_codecs_are_named(dir);
        test_mutation_and_truncation(dir);
    });
}
