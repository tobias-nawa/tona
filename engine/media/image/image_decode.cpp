// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "media/image/image_decode.h"

#include <cctype>
#include <cstring>
#include <memory>
#include <stdexcept>

// Only the formats the API documents; the dimension limit makes stb refuse a huge header before it allocates
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_GIF
#define STBI_NO_STDIO
#define STBI_NO_LINEAR
#define STBI_NO_HDR
#define STBI_MAX_DIMENSIONS (1 << 14)
#define STB_IMAGE_IMPLEMENTATION
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wcast-qual"
#pragma GCC diagnostic ignored "-Wimplicit-fallthrough"
#ifndef __clang__
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#endif
#include "third_party/stb_image.h"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

namespace tona::vision {

namespace {

int b64_value(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+' || c == '-') return 62;  // "-" and "_" of the URL-safe alphabet are accepted too
    if (c == '/' || c == '_') return 63;
    return -1;
}

bool starts_with_ci(std::string_view s, std::string_view p) {
    if (s.size() < p.size()) return false;
    for (size_t i = 0; i < p.size(); i++)
        if (std::tolower((unsigned char)s[i]) != p[i]) return false;
    return true;
}

struct Free {
    void operator()(unsigned char* p) const { stbi_image_free(p); }
};

}  // namespace

std::vector<uint8_t> base64_decode(std::string_view s) {
    std::vector<uint8_t> out;
    out.reserve(s.size() / 4 * 3 + 3);
    uint32_t acc = 0;
    int bits = 0;
    size_t pad = 0;
    for (const char ch : s) {
        const auto c = static_cast<unsigned char>(ch);
        if (c == '\n' || c == '\r') continue;
        if (c == '=') {
            pad++;
            continue;
        }
        const int v = b64_value(c);
        if (v < 0 || pad > 0) throw std::invalid_argument("image data is not valid base64");
        acc = (acc << 6) | uint32_t(v), bits += 6;
        if (bits >= 8) bits -= 8, out.push_back(uint8_t(acc >> bits)), acc &= (1u << bits) - 1;
    }
    if (pad > 2 || bits >= 6) throw std::invalid_argument("image data is not valid base64");
    return out;
}

std::vector<uint8_t> data_uri_bytes(std::string_view url, size_t max_bytes) {
    if (starts_with_ci(url, "http://") || starts_with_ci(url, "https://"))
        throw std::invalid_argument(
            "image URLs are not fetched by this server; send the image as a base64 data URI "
            "(data:image/png;base64,...)");
    if (!starts_with_ci(url, "data:"))
        throw std::invalid_argument("image_url must be a base64 data URI (data:image/png;base64,...)");
    const size_t comma = url.find(',');
    if (comma == std::string_view::npos || !url.substr(0, comma).contains(";base64"))
        throw std::invalid_argument("image data URI must be base64 encoded (data:image/png;base64,...)");
    const std::string_view body = url.substr(comma + 1);
    if (body.size() / 4 * 3 > max_bytes + 3) throw std::invalid_argument("image is larger than the limit");
    auto bytes = base64_decode(body);
    if (bytes.size() > max_bytes) throw std::invalid_argument("image is larger than the limit");
    return bytes;
}

Image decode_image(const uint8_t* data, size_t n, const DecodeLimits& lim) {
    if (n == 0) throw std::invalid_argument("image is empty");
    if (n > lim.max_bytes) throw std::invalid_argument("image is larger than the limit");
    if (n >= 12 && std::memcmp(data, "RIFF", 4) == 0 && std::memcmp(data + 8, "WEBP", 4) == 0)
        throw std::invalid_argument("WebP images are not supported yet; send PNG, JPEG or GIF");
    int w = 0, h = 0, comp = 0;
    if (!stbi_info_from_memory(data, int(n), &w, &h, &comp))
        throw std::invalid_argument("unsupported or damaged image; send PNG, JPEG or GIF");
    if (w <= 0 || h <= 0 || int64_t(w) * h > lim.max_pixels)
        throw std::invalid_argument("image has more pixels than the limit");
    int cw = 0, ch = 0, cc = 0;
    std::unique_ptr<unsigned char, Free> px(stbi_load_from_memory(data, int(n), &cw, &ch, &cc, 3));
    if (!px || cw != w || ch != h) throw std::invalid_argument("damaged image");
    Image img;
    img.w = w, img.h = h;
    img.rgb.assign(px.get(), px.get() + size_t(w) * h * 3);
    Sha256 sh;
    const int32_t dims[2] = {w, h};
    sh.update(dims, sizeof dims);
    sh.update(img.rgb.data(), img.rgb.size());
    img.hash = sh.finish();
    return img;
}

}  // namespace tona::vision
