// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Image decoding for the API image parts: base64, data URIs, PNG/JPEG/GIF, limits and refusals, SHA-256 vectors.
#include <string>

#include "media/image/image_decode.h"
#include "testing/test_support.h"

using tona::test::throws;
using namespace tona::vision;

namespace {

const char* kPng =
    "iVBORw0KGgoAAAANSUhEUgAAAAMAAAACCAIAAAASFvFNAAAAHUlEQVR42mP4z8DA8J+BgeE/E7eI3IlTp/7/"
    "ZwAAP5UHl1D+oB4AAAAASUVORK5CYII=";
const char* kPngAlpha =
    "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAYAAAD0In+KAAAAEUlEQVR4nGPkEpFjkJOT+w8AA68Bl/LMqe4AAAAASUVORK5CYII=";
const char* kGif = "R0lGODdhBAAEAIEAAACAAAAAAAAAAAAAACwAAAAABAAEAAAICQABCBxIsCCAgAA7";

std::string hex(const Digest& d) {
    std::string s;
    for (const uint8_t b : d) s += "0123456789abcdef"[b >> 4], s += "0123456789abcdef"[b & 15];
    return s;
}

void test_sha256() {
    EXPECT(hex(sha256("", 0)) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    EXPECT(hex(sha256("abc", 3)) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    const std::string m = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    EXPECT(hex(sha256(m.data(), m.size())) == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    const std::string million(1000000, 'a');  // in uneven pieces: the buffer logic
    Sha256 s;
    for (size_t i = 0; i < million.size(); i += 777)
        s.update(million.data() + i, std::min<size_t>(777, million.size() - i));
    EXPECT(hex(s.finish()) == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
}

void test_base64() {
    const auto v = base64_decode("TWFu");
    EXPECT(v.size() == 3 && v[0] == 'M' && v[2] == 'n');
    EXPECT(base64_decode("TWE=").size() == 2 && base64_decode("TQ==").size() == 1 && base64_decode("TQ").size() == 1);
    EXPECT(base64_decode("TW\nFu").size() == 3);
    EXPECT(throws([] { base64_decode("TW*u"); }));
    EXPECT(throws([] { base64_decode("T=Fu"); }));
    EXPECT(throws([] { base64_decode("T"); }));
}

void test_data_uri() {
    const std::string png = std::string("data:image/png;base64,") + kPng;
    EXPECT(data_uri_bytes(png, 1 << 20).size() > 20);
    EXPECT(throws([&] { data_uri_bytes(png, 10); }));
    EXPECT(throws([] { data_uri_bytes("data:image/png,AAAA", 100); }));
    EXPECT(throws([] { data_uri_bytes("/etc/passwd", 100); }));
    EXPECT(throws([] { data_uri_bytes("file:///etc/passwd", 100); }));
    try {
        data_uri_bytes("HTTPS://example.invalid/a.png", 100);
        EXPECT(false);
    } catch (const std::invalid_argument& e) {
        EXPECT(std::string(e.what()).contains("not fetched"));
    }
}

void test_decode() {
    const auto png = base64_decode(kPng);
    const Image a = decode_image(png.data(), png.size());
    EXPECT(a.w == 3 && a.h == 2 && a.rgb.size() == 18);
    EXPECT(a.rgb[0] == 255 && a.rgb[1] == 0 && a.rgb[3] == 0 && a.rgb[4] == 255 && a.rgb[12] == 200 &&
           a.rgb[14] == 202 && a.rgb[17] == 255);
    const Image b = decode_image(png.data(), png.size());
    EXPECT(a.hash == b.hash);
    auto changed = a;
    changed.rgb[0] ^= 1;
    Sha256 s;
    const int32_t dims[2] = {3, 2};
    s.update(dims, sizeof dims), s.update(changed.rgb.data(), changed.rgb.size());
    EXPECT(s.finish() != a.hash);
    const auto al = base64_decode(kPngAlpha);
    const Image c = decode_image(al.data(), al.size());
    EXPECT(c.w == 2 && c.h == 1 && c.rgb.size() == 6 && c.rgb[3] == 40 && c.rgb[5] == 60);
    const auto gif = base64_decode(kGif);
    const Image g = decode_image(gif.data(), gif.size());
    EXPECT(g.w == 4 && g.h == 4 && g.rgb.size() == 48);
}

void test_refusals() {
    const auto png = base64_decode(kPng);
    EXPECT(throws([] { decode_image(nullptr, 0); }));
    EXPECT(throws([&] { decode_image(png.data(), png.size() / 2); }));
    const uint8_t junk[64] = {1, 2, 3};
    EXPECT(throws([&] { decode_image(junk, sizeof junk); }));
    const uint8_t webp[16] = {'R', 'I', 'F', 'F', 0, 0, 0, 0, 'W', 'E', 'B', 'P'};
    try {
        decode_image(webp, sizeof webp);
        EXPECT(false);
    } catch (const std::invalid_argument& e) {
        EXPECT(std::string(e.what()).contains("WebP"));
    }
    DecodeLimits tight;
    tight.max_pixels = 5;
    EXPECT(throws([&] { decode_image(png.data(), png.size(), tight); }));
    tight = {};
    tight.max_bytes = 10;
    EXPECT(throws([&] { decode_image(png.data(), png.size(), tight); }));
}

std::string why_refused(const std::vector<uint8_t>& bytes) {
    try {
        decode_image(bytes.data(), bytes.size());
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    return "";
}

void put_be32(std::vector<uint8_t>& v, uint32_t x) {
    for (int sh = 24; sh >= 0; sh -= 8) v.push_back(uint8_t(x >> sh));
}

void png_chunk(std::vector<uint8_t>& png, const char* type, const std::vector<uint8_t>& body) {
    put_be32(png, uint32_t(body.size()));
    png.insert(png.end(), type, type + 4);
    png.insert(png.end(), body.begin(), body.end());
    put_be32(png, 0);  // stb does not check the CRC
}

// A 1x1 RGB PNG whose zlib stream is stored blocks of zeros: the header allows 4 bytes, the stream inflates to 3 MB
void test_inflate_bomb() {
    std::vector<uint8_t> png = {0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a};
    std::vector<uint8_t> ihdr;
    put_be32(ihdr, 1), put_be32(ihdr, 1);
    ihdr.insert(ihdr.end(), {8, 2, 0, 0, 0});
    png_chunk(png, "IHDR", ihdr);
    std::vector<uint8_t> z = {0x78, 0x01};
    constexpr size_t kBlocks = 48, kBlock = 65535;  // ~3 MB inflated
    for (size_t i = 0; i < kBlocks; i++) {
        z.push_back(i + 1 == kBlocks ? 1 : 0);
        z.insert(z.end(), {uint8_t(kBlock & 255), uint8_t(kBlock >> 8), uint8_t(~kBlock & 255), uint8_t(~kBlock >> 8)});
        z.insert(z.end(), kBlock, 0);
    }
    put_be32(z, 0);
    png_chunk(png, "IDAT", z);
    png_chunk(png, "IEND", {});
    EXPECT(why_refused(png) == "damaged image");
    // The cap is per decode: an ordinary image still decodes right after the refused one
    const auto ok = base64_decode(kPng);
    EXPECT(why_refused(ok).empty());
}

// SOI, a progressive SOF for one 8x8 component, then `scans` SOS segments, each followed by one entropy byte
std::vector<uint8_t> jpeg_with_scans(int scans) {
    std::vector<uint8_t> j = {0xFF, 0xD8, 0xFF, 0xC2, 0x00, 0x0B, 8, 0, 8, 0, 8, 1, 1, 0x11, 0};
    for (int i = 0; i < scans; i++) {
        j.insert(j.end(), {0xFF, 0xDA, 0x00, 0x08, 1, 1, 0x00, 0, 0x3F, 0x00, 0x12, 0xFF, 0x00});
    }
    j.insert(j.end(), {0xFF, 0xD9});
    return j;
}

void test_scan_limit() {
    EXPECT(why_refused(jpeg_with_scans(200000)) == "JPEG has too many scans");
    EXPECT(why_refused(jpeg_with_scans(1001)) == "JPEG has too many scans");
    EXPECT(why_refused(jpeg_with_scans(10)) != "JPEG has too many scans");
}

}  // namespace

int main() {
    test_sha256();
    test_base64();
    test_data_uri();
    test_decode();
    test_refusals();
    test_inflate_bomb();
    test_scan_limit();
    return tona::test::finish("vision_decode");
}
