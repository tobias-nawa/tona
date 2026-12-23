// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Every entry of readable_formats() decodes a real sample on this platform, and the unsupported-format error names
// exactly the available entries. A new entry without a sample here fails the test.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <numbers>
#include <string>
#include <vector>

#include "media/audio/aac_isolate.h"
#include "media/audio/native_decode.h"
#include "media/audio/wav.h"
#include "testing/test_support.h"

using namespace tona::audio;
namespace fs = std::filesystem;

namespace {

struct Sample {
    const char* format;
    const char* file;  // in the seeds directory; empty = built here
    const char* name;  // the file name the caller would pass
};

constexpr Sample kSamples[] = {
    {"WAV", "sine_440hz.wav", "a.wav"},
    {"MP3", "sine_440hz.mp3", "a.mp3"},
    {"FLAC", "sine_440hz.flac", "a.flac"},
    {"OGG Vorbis", "sine_440hz.ogg", "a.ogg"},
    {"OGG Opus", "sine_440hz.opus", "a.opus"},
    {"AIFF", "", "a.aiff"},
    {"CAF", "sine_alac_stereo16.caf", "a.caf"},
    {"WebM with Opus", "sine_opus.webm", "a.webm"},
    {"ALAC in M4A", "sine_alac_mono24.m4a", "a.m4a"},
    {"AAC in ADTS, M4A, and MP4", "sine_aac.aac", "a.aac"},
};

std::string read_file(const fs::path& dir, const char* name) {
    std::ifstream in(dir / name, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void put_be(std::string& out, uint64_t v, int bytes) {
    for (int i = bytes - 1; i >= 0; --i) out.push_back(static_cast<char>((v >> (8 * i)) & 0xFF));
}

// 16-bit mono AIFF at 16 kHz holding a 440 Hz sine; the rate is written as the 80-bit extended float AIFF uses.
std::string make_aiff() {
    constexpr int kRate = 16000;
    constexpr int kFrames = kRate / 10;
    std::string pcm;
    for (int i = 0; i < kFrames; ++i) {
        const double s = 0.5 * std::sin(2.0 * std::numbers::pi * 440.0 * i / kRate);
        put_be(pcm, static_cast<uint16_t>(static_cast<int16_t>(std::lround(s * 32767.0))), 2);
    }
    constexpr int kRateBits = std::bit_width(static_cast<unsigned>(kRate));  // bits of the integer mantissa
    std::string comm;
    put_be(comm, 1, 2);
    put_be(comm, kFrames, 4);
    put_be(comm, 16, 2);
    put_be(comm, 16383 + kRateBits - 1, 2);                             // exponent
    put_be(comm, static_cast<uint64_t>(kRate) << (64 - kRateBits), 8);  // mantissa, top bit set
    std::string ssnd;
    put_be(ssnd, 0, 4);
    put_be(ssnd, 0, 4);
    ssnd += pcm;
    std::string body = "AIFF";
    body += "COMM";
    put_be(body, comm.size(), 4);
    body += comm;
    body += "SSND";
    put_be(body, ssnd.size(), 4);
    body += ssnd;
    std::string out = "FORM";
    put_be(out, body.size(), 4);
    return out + body;
}

void test_every_format_decodes(const fs::path& dir) {
    for (const ReadableFormat& f : readable_formats()) {
        const auto* sample = std::find_if(std::begin(kSamples), std::end(kSamples),
                                          [&](const Sample& s) { return std::string(s.format) == f.name; });
        EXPECT(sample != std::end(kSamples));  // a new table entry needs a sample above
        if (sample == std::end(kSamples) || !f.available) continue;
        const std::string bytes = std::string(sample->file).empty() ? make_aiff() : read_file(dir, sample->file);
        const auto pcm = decode_audio_to_pcm16k(bytes, sample->name);
        EXPECT(pcm.ok());
        if (!pcm.ok()) {
            std::fprintf(stderr, "%s: %s\n", f.name, pcm.error.message.c_str());
            continue;
        }
        const float peak = pcm.value.empty() ? 0.0f : *std::max_element(pcm.value.begin(), pcm.value.end());
        EXPECT(pcm.value.size() >= tona::audio::kTargetSampleRate / 20 && peak > 0.05f);
    }
}

void test_error_names_the_available_formats() {
    const auto res = decode_native_audio("not audio at all", "x.bin");
    EXPECT(!res.ok());
    for (const ReadableFormat& f : readable_formats()) {
        EXPECT((res.error.message.find(f.name) != std::string::npos) == f.available);
    }
}

// The helper's time budget follows the input size by one formula: startup plus bytes at the floor rate.
void test_helper_budget_follows_input() {
    using namespace tona::audio::isolate;
    EXPECT(limits_for(0).wall_ms == kHelperStartupMs);
    const size_t mib = 1U << 20;
    EXPECT(limits_for(mib).wall_ms == kHelperStartupMs + static_cast<int>(mib * 1000 / kMinDecodeBytesPerSecond));
    EXPECT(limits_for(10 * mib).wall_ms > limits_for(mib).wall_ms);
}

}  // namespace

int main(int argc, char** argv) {
    const fs::path dir = argc > 1 ? argv[1] : ".";
    return tona::test::run("readable_formats", [&] {
        test_every_format_decodes(dir);
        test_error_names_the_available_formats();
        test_helper_budget_follows_input();
    });
}
