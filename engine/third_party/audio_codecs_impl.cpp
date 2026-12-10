// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// In-process MP3 (dr_mp3), FLAC (dr_flac), and OGG Vorbis (stb_vorbis) streaming decoders.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "media/audio/native_decode.h"

#define DR_MP3_IMPLEMENTATION
#define DR_MP3_NO_STDIO
#define DR_MP3_ONLY_MP3

#define DR_FLAC_IMPLEMENTATION
#define DR_FLAC_NO_STDIO

#define STB_VORBIS_NO_STDIO
#define STB_VORBIS_NO_PUSHDATA_API
#define STB_VORBIS_NO_INTEGER_CONVERSION
#define STB_VORBIS_NO_COMMENTS

#if defined(_MSC_VER)
#pragma warning(push, 0)
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wunused-variable"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wcast-qual"
#pragma GCC diagnostic ignored "-Wimplicit-fallthrough"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wshadow"
#pragma GCC diagnostic ignored "-Wtype-limits"
#ifndef __clang__
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
#endif

#include "third_party/dr_flac.h"
#include "third_party/dr_mp3.h"
// NOLINTNEXTLINE(bugprone-suspicious-include) -- stb_vorbis is distributed upstream as a single-file .c library
#include "third_party/stb_vorbis.c"

#undef L
#undef C
#undef R
#undef CHECK
#undef EOP
#undef LINE_OP

#if defined(_MSC_VER)
#pragma warning(pop)
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

namespace tona::audio {

namespace {

constexpr size_t kDecodeChunkFrames = 4096;

bool valid_stream_params(int channels, int sample_rate) {
    return channels >= 1 && channels <= kMaxChannels && sample_rate >= kMinSampleRate && sample_rate <= kMaxSampleRate;
}

AudioResult<std::vector<float>> finish_stream(StreamingResampler& resampler, const char* codec_label) {
    AudioResult<std::vector<float>> res;
    if (resampler.overflowed() || !resampler.finish()) {
        res.error = {AudioErrorKind::PayloadTooLarge, "audio_too_long",
                     std::string(codec_label) + " audio exceeds maximum supported duration"};
        return res;
    }
    if (resampler.output().empty()) {
        res.error = {AudioErrorKind::InvalidInput, "audio_decode_failed",
                     std::string(codec_label) + " audio contains no decodable samples"};
        return res;
    }
    res.value = std::move(resampler.output());
    return res;
}

struct Mp3Guard {
    drmp3 state{};
    ~Mp3Guard() { drmp3_uninit(&state); }
};

struct FlacDeleter {
    void operator()(drflac* p) const { drflac_close(p); }
};

struct VorbisDeleter {
    void operator()(stb_vorbis* p) const { stb_vorbis_close(p); }
};

}  // namespace

AudioResult<std::vector<float>> decode_mp3_pcm16k(std::string_view bytes, size_t max_output_samples) {
    AudioResult<std::vector<float>> res;
    Mp3Guard guard;
    if (!drmp3_init_memory(&guard.state, bytes.data(), bytes.size(), nullptr)) {
        res.error = {AudioErrorKind::InvalidInput, "audio_decode_failed", "Could not decode MP3 audio stream"};
        return res;
    }
    const int channels = static_cast<int>(guard.state.channels);
    const int rate = static_cast<int>(guard.state.sampleRate);
    if (!valid_stream_params(channels, rate)) {
        res.error = {AudioErrorKind::InvalidInput, "audio_decode_failed", "MP3 channel count or sample rate invalid"};
        return res;
    }
    StreamingResampler resampler(rate, kTargetSampleRate, max_output_samples);
    std::vector<float> interleaved(kDecodeChunkFrames * static_cast<size_t>(channels));
    std::vector<float> mono;
    while (true) {
        const drmp3_uint64 got = drmp3_read_pcm_frames_f32(&guard.state, kDecodeChunkFrames, interleaved.data());
        if (got == 0) break;
        mix_interleaved_to_mono(interleaved.data(), static_cast<size_t>(got), channels, mono);
        if (!resampler.push(mono.data(), mono.size())) break;
    }
    return finish_stream(resampler, "MP3");
}

AudioResult<std::vector<float>> decode_flac_pcm16k(std::string_view bytes, size_t max_output_samples) {
    AudioResult<std::vector<float>> res;
    std::unique_ptr<drflac, FlacDeleter> flac(drflac_open_memory(bytes.data(), bytes.size(), nullptr));
    if (!flac) {
        res.error = {AudioErrorKind::InvalidInput, "audio_decode_failed", "Could not decode FLAC audio stream"};
        return res;
    }
    const int channels = static_cast<int>(flac->channels);
    const int rate = static_cast<int>(flac->sampleRate);
    if (!valid_stream_params(channels, rate)) {
        res.error = {AudioErrorKind::InvalidInput, "audio_decode_failed", "FLAC channel count or sample rate invalid"};
        return res;
    }
    const size_t limit = std::min(max_output_samples, kMaxDecodedSamples);
    if (flac->totalPCMFrameCount > 0) {
        const double projected = static_cast<double>(flac->totalPCMFrameCount) *
                                 (static_cast<double>(kTargetSampleRate) / static_cast<double>(rate));
        if (!std::isfinite(projected) || projected > static_cast<double>(limit) + 1.0) {
            res.error = {AudioErrorKind::PayloadTooLarge, "audio_too_long",
                         "FLAC audio exceeds maximum supported duration"};
            return res;
        }
    }
    StreamingResampler resampler(rate, kTargetSampleRate, limit);
    std::vector<float> interleaved(kDecodeChunkFrames * static_cast<size_t>(channels));
    std::vector<float> mono;
    while (true) {
        const drflac_uint64 got = drflac_read_pcm_frames_f32(flac.get(), kDecodeChunkFrames, interleaved.data());
        if (got == 0) break;
        mix_interleaved_to_mono(interleaved.data(), static_cast<size_t>(got), channels, mono);
        if (!resampler.push(mono.data(), mono.size())) break;
    }
    return finish_stream(resampler, "FLAC");
}

AudioResult<std::vector<float>> decode_vorbis_pcm16k(std::string_view bytes, size_t max_output_samples) {
    AudioResult<std::vector<float>> res;
    if (bytes.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
        res.error = {AudioErrorKind::PayloadTooLarge, "payload_too_large", "OGG Vorbis input exceeds decoder limit"};
        return res;
    }
    int open_err = 0;
    const auto* raw = reinterpret_cast<const unsigned char*>(bytes.data());
    // Hard 8 MiB arena caps all stb_vorbis setup allocations against crafted headers.
    constexpr size_t kVorbisArenaBytes = 8ULL << 20;
    std::vector<char> arena(kVorbisArenaBytes);
    const stb_vorbis_alloc alloc{arena.data(), static_cast<int>(arena.size())};
    std::unique_ptr<stb_vorbis, VorbisDeleter> vorbis(
        stb_vorbis_open_memory(raw, static_cast<int>(bytes.size()), &open_err, &alloc));
    if (!vorbis) {
        res.error = {AudioErrorKind::InvalidInput, "audio_decode_failed", "Could not decode OGG Vorbis audio stream"};
        return res;
    }
    const stb_vorbis_info info = stb_vorbis_get_info(vorbis.get());
    const int channels = info.channels;
    const int rate = static_cast<int>(info.sample_rate);
    if (!valid_stream_params(channels, rate)) {
        res.error = {AudioErrorKind::InvalidInput, "audio_decode_failed",
                     "OGG Vorbis channel count or sample rate invalid"};
        return res;
    }
    StreamingResampler resampler(rate, kTargetSampleRate, max_output_samples);
    const size_t chunk_samples = kDecodeChunkFrames * static_cast<size_t>(channels);
    std::vector<float> interleaved(chunk_samples);
    std::vector<float> mono;
    while (true) {
        const int got = stb_vorbis_get_samples_float_interleaved(vorbis.get(), channels, interleaved.data(),
                                                                 static_cast<int>(chunk_samples));
        if (got <= 0) break;
        mix_interleaved_to_mono(interleaved.data(), static_cast<size_t>(got), channels, mono);
        if (!resampler.push(mono.data(), mono.size())) break;
    }
    return finish_stream(resampler, "OGG Vorbis");
}

}  // namespace tona::audio
