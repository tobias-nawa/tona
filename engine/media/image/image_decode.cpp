// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "media/image/image_decode.h"

#include <cctype>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>

// stb allocates every buffer through these. While a decode runs, the live total is capped (see DecodeBudget): a PNG
// whose IDAT inflates far past its header dimensions would otherwise grow stb's zlib buffer by doubling to gigabytes.
namespace {
thread_local int64_t g_budget = -1;  // bytes still allowed; negative: no decode running, no cap
constexpr size_t kHeader = 16;       // keeps 16-byte alignment and stores the size for free/realloc

void* capped_malloc(size_t n) {
    if (g_budget >= 0 && (n > static_cast<uint64_t>(g_budget) || n > SIZE_MAX - kHeader)) return nullptr;
    auto* raw = static_cast<unsigned char*>(std::malloc(n + kHeader));
    if (!raw) return nullptr;
    std::memcpy(raw, &n, sizeof n);
    if (g_budget >= 0) g_budget -= static_cast<int64_t>(n);
    return raw + kHeader;
}

void capped_free(void* p) {
    if (!p) return;
    auto* raw = static_cast<unsigned char*>(p) - kHeader;
    size_t n;
    std::memcpy(&n, raw, sizeof n);
    if (g_budget >= 0) g_budget += static_cast<int64_t>(n);
    std::free(raw);
}

void* capped_realloc(void* p, size_t n) {
    if (!p) return capped_malloc(n);
    size_t old;
    std::memcpy(&old, static_cast<unsigned char*>(p) - kHeader, sizeof old);
    void* q = capped_malloc(n);  // old and new coexist during the copy, so both count
    if (!q) return nullptr;
    std::memcpy(q, p, old < n ? old : n);
    capped_free(p);
    return q;
}
}  // namespace

#define STBI_MALLOC(sz) capped_malloc(sz)
#define STBI_REALLOC(p, sz) capped_realloc(p, sz)
#define STBI_FREE(p) capped_free(p)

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

// Live-memory cap of one decode: raw rows + decoded rows + RGB copy stay under 20 bytes per pixel even for 16-bit
// RGBA (8 + 8 + 3), and a fixed margin covers tiny images and stb's tables. Restores "no cap" when the decode ends.
struct DecodeBudget {
    explicit DecodeBudget(int64_t pixels) { g_budget = pixels * 20 + (int64_t{1} << 20); }
    ~DecodeBudget() { g_budget = -1; }
};

// A progressive JPEG with hundreds of thousands of tiny scans keeps stb busy for minutes. libjpeg-turbo bounds this
// with max_scans (djpeg/jpegtran -maxscans); real files have at most a few dozen scans.
constexpr int kMaxJpegScans = 1000;

bool jpeg_has_too_many_scans(const uint8_t* d, size_t n) {
    if (n < 4 || d[0] != 0xFF || d[1] != 0xD8) return false;
    int scans = 0;
    size_t i = 2;
    while (i + 1 < n) {
        if (d[i] != 0xFF) {
            i++;
            continue;
        }
        const uint8_t m = d[i + 1];
        if (m == 0xFF) {
            i++;
            continue;
        }
        if (m == 0x00 || m == 0x01 || (m >= 0xD0 && m <= 0xD8)) {
            i += 2;
            continue;
        }
        if (m == 0xD9) break;
        if (i + 3 >= n) break;
        if (m == 0xDA && ++scans > kMaxJpegScans) return true;
        i += 2 + (size_t(d[i + 2]) << 8 | d[i + 3]);  // marker segment; entropy data after SOS is skipped byte by byte
    }
    return false;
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
    if (jpeg_has_too_many_scans(data, n)) throw std::invalid_argument("JPEG has too many scans");
    const DecodeBudget budget(int64_t(w) * h);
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
