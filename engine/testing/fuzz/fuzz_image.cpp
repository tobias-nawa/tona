// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// libFuzzer: the image parts of the API. The first byte picks the path: bytes -> decoder (PNG, JPEG, GIF), or text ->
// data URI and base64. std::invalid_argument is the allowed answer (HTTP 400); crashes, sanitizer findings and other
// exceptions are findings. Build and run: scripts/fuzz.sh
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>

#include "media/image/image_decode.h"

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (size < 1) return 0;
    try {
        if (data[0] % 2 == 0) {
            tona::vision::DecodeLimits lim;
            lim.max_pixels = 4'000'000;  // keeps one run short; the limit logic is the same at 40 MP
            (void)tona::vision::decode_image(data + 1, size - 1, lim);
        } else {
            const std::string s(reinterpret_cast<const char*>(data + 1), size - 1);
            (void)tona::vision::data_uri_bytes(s, size_t(1) << 20);
        }
    } catch (const std::invalid_argument&) {
        return 0;
    }
    return 0;
}
