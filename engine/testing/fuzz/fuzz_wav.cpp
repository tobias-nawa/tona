// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// libFuzzer: RIFF/WAV container parser and Lanczos-3 mono resampler.
// Build and run: scripts/fuzz.sh
#include <cstdint>
#include <string_view>

#include "media/audio/wav.h"

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    const std::string_view bytes(reinterpret_cast<const char*>(data), size);
    (void)tona::audio::is_wav_container(bytes);
    const auto decoded = tona::audio::decode_wav_mono(bytes);
    if (!decoded.ok()) return 0;
    if (decoded.value.sample_rate > 0 && decoded.value.samples.size() <= 100000) {
        (void)tona::audio::resample_mono(decoded.value.samples, decoded.value.sample_rate);
    }
    return 0;
}
