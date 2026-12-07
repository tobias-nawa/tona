// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Image parts of the API: data URI, base64, decoding to RGB8. Every error is a std::invalid_argument whose text goes to
// the client as HTTP 400 (it says what to change); nothing here reads a file or opens a network connection.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "media/image/sha256.h"

namespace tona::vision {

struct Image {
    int w = 0, h = 0;
    std::vector<uint8_t> rgb;  // h rows of w pixels, 3 bytes each; alpha is dropped as in the reference processors
    Digest hash{};             // SHA-256 over "w", "h" and the pixels (cache key of the image, never of its file bytes)
};

struct DecodeLimits {
    size_t max_bytes = size_t(20) << 20;  // encoded image
    int64_t max_pixels = 40'000'000;      // before the resize
};

// Standard base64 (RFC 4648, padding optional, no whitespace except line breaks inside)
std::vector<uint8_t> base64_decode(std::string_view s);
// Bytes of a `data:image/<type>;base64,<data>` URI. "http(s)://" gives a message that URL fetching is off; every other
// form (a file path, another scheme, no base64) is refused.
std::vector<uint8_t> data_uri_bytes(std::string_view url, size_t max_bytes);
// PNG, JPEG and GIF (first frame). WebP and every other format: "unsupported" with the list of formats.
Image decode_image(const uint8_t* data, size_t n, const DecodeLimits& lim = {});

}  // namespace tona::vision
