// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Inkling's quantized KV row on Metal against the golden bytes (models/tests/kv_row_golden.h): inkling_kv_commit8
// writes one position of 2 KV heads of 64 in int8 and in int4, with all 32 lanes of every simdgroup active, into a
// buffer filled with 0xaa first. A lane that wrote only its half of a 4-bit byte would leave the other nibble at 0xa
// and miss the golden byte. The row of the second position must land at row_bytes behind the first and leave the first
// untouched.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "backends/metal/device.h"
#include "backends/metal/kernels/params.h"
#include "models/kv_int8.h"
#include "models/tests/kv_row_golden.h"
#include "testing/test_guard.h"

namespace {

int g_fail = 0;

namespace gold = tona::kv8::golden;
using tona::metal::Buf;
using tona::metal::Device;
using tona::metal::Dispatch;

void upload(const Buf& b, const uint32_t* bits, size_t n, size_t at) { std::memcpy(b.f32() + at, bits, n * 4); }

// Two positions with the same golden K and V; returns the bytes of both rows
std::vector<uint8_t> commit(Device& dev, uint32_t bits) {
    const tona::kv8::RowFormat f = bits == 4 ? tona::kv8::kInt4 : tona::kv8::kInt8;
    const size_t rb = (size_t)tona::kv8::row_bytes(gold::kNkv, gold::kHd, f), n = (size_t)gold::kNkv * gold::kHd;
    const Buf k = dev.floats(2 * n), v = dev.floats(2 * n), kv = dev.floats((2 * rb + 3) / 4);
    for (size_t t = 0; t < 2; t++) upload(k, gold::kK, n, t * n), upload(v, gold::kV, n, t * n);
    std::memset(kv.b.contents, 0xaa, kv.b.length);
    tona::metal::InklingAttnParams p{};
    p.nh = gold::kNkv, p.nkv = gold::kNkv, p.hd = gold::kHd, p.nb = 2, p.pos0 = 0, p.kv_bits = bits;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [dev.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        Dispatch d{enc, dev};
        d.run("inkling_kv_commit8", {k, v, kv}, p, MTLSizeMake(2, gold::kNkv, 2), MTLSizeMake(32, 1, 1));
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    const uint8_t* r = (const uint8_t*)kv.b.contents;
    return std::vector<uint8_t>(r, r + 2 * rb);
}

// The golden row read back on the GPU through both read paths, against kv8::read_value on the host
void check_read(Device& dev, uint32_t bits, const uint8_t* row, size_t row_n) {
    const tona::kv8::RowFormat f = bits == 4 ? tona::kv8::kInt4 : tona::kv8::kInt8;
    const size_t n = 2 * (size_t)gold::kNkv * gold::kHd;
    const Buf kv = dev.floats((row_n + 3) / 4), out = dev.floats(2 * n);
    std::memcpy(kv.b.contents, row, row_n);
    tona::metal::InklingAttnParams p{};
    p.nkv = gold::kNkv, p.hd = gold::kHd, p.kv_bits = bits;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [dev.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        Dispatch d{enc, dev};
        d.run("inkling_kv_read_test", {kv, out}, p, MTLSizeMake(1, 1, 1), MTLSizeMake(n / 4, 1, 1));
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    for (size_t path = 0; path < 2; path++)
        for (size_t i = 0; i < n; i++) {
            const int head = (int)(i / (size_t{2} * gold::kHd)), d = (int)(i % gold::kHd);
            const bool is_v = (i / gold::kHd) % 2 == 1;
            const float want = tona::kv8::read_value(row, {gold::kNkv, gold::kHd, f}, head, is_v, d);
            if (out.f32()[path * n + i] != want) {
                std::fprintf(stderr, "int%u read path %zu: head %d %s value %d is %g, host %g\n", bits, path, head,
                             is_v ? "V" : "K", d, out.f32()[path * n + i], want);
                g_fail++;
                return;
            }
        }
}

void check(Device& dev, uint32_t bits, const uint8_t* want, size_t want_n) {
    const std::vector<uint8_t> got = commit(dev, bits);
    if (got.size() != 2 * want_n) {
        std::fprintf(stderr, "int%u: row of %zu bytes, golden %zu\n", bits, got.size() / 2, want_n);
        g_fail++;
        return;
    }
    for (size_t row = 0; row < 2; row++)
        for (size_t i = 0; i < want_n; i++)
            if (got[row * want_n + i] != want[i]) {
                std::fprintf(stderr, "int%u: row %zu byte %zu is 0x%02x, golden 0x%02x\n", bits, row, i,
                             got[row * want_n + i], want[i]);
                g_fail++;
                return;
            }
}

}  // namespace

static int test_main() {
    Device dev;
    check(dev, 8, gold::kRowK8V8, sizeof gold::kRowK8V8);
    check(dev, 4, gold::kRowK4V4, sizeof gold::kRowK4V4);
    check_read(dev, 8, gold::kRowK8V8, sizeof gold::kRowK8V8);
    check_read(dev, 4, gold::kRowK4V4, sizeof gold::kRowK4V4);
    if (g_fail != 0) return 1;
    std::printf("ink_kv_row: ok\n");
    return 0;
}

int main() {
    return tona::test::guard("ink_kv_row", [] { return test_main(); });
}
