// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// libFuzzer: unified native audio decoders (WAV, MP3, FLAC, OGG Vorbis, OGG Opus, container detection, resampler).
// Build and run: scripts/fuzz.sh
#include <cstdint>
#include <string>
#include <string_view>

#include "media/audio/native_decode.h"
#include "media/audio/wav.h"

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (size == 0) return 0;
    // Cap decoded output to 4 seconds at 16 kHz so crafted decompression bombs trigger PayloadTooLarge quickly.
    constexpr size_t kFuzzMaxSamples = 16000ULL * 4ULL;
    const std::string_view bytes(reinterpret_cast<const char*>(data), size);
    const auto detected = tona::audio::detect_audio_container(bytes);
    if (detected != tona::audio::AudioContainer::Unknown) {
        (void)tona::audio::decode_audio_to_pcm16k(bytes, {}, kFuzzMaxSamples);
        return 0;
    }
    static constexpr const char* kExts[] = {"a.wav", "a.mp3", "a.flac", "a.ogg", "a.opus", "a.m4a", "a.aac", "a.webm"};
    const std::string filename = kExts[data[0] % (sizeof(kExts) / sizeof(kExts[0]))];
    (void)tona::audio::decode_audio_to_pcm16k(bytes, filename, kFuzzMaxSamples);
    return 0;
}
