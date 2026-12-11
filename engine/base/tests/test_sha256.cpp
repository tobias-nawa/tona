// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// FIPS 180-4 SHA-256 test vectors for engine/base/sha256.
#include <cstdio>
#include <string>

#include "base/sha256.h"

namespace {

int g_fails = 0;

void check(bool ok, const char* expr, int line) {
    if (!ok) {
        fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        g_fails++;
    }
}

#define EXPECT(x) check(static_cast<bool>(x), #x, __LINE__)

void test_known_vectors() {
    EXPECT(tona::sha256_hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    EXPECT(tona::sha256_hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    const std::string two_blocks = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    EXPECT(tona::sha256_hex(two_blocks) == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    // Boundary length where padding wraps into a second 64-byte block (56 bytes).
    const std::string boundary(56, 'a');
    EXPECT(tona::sha256_hex(boundary) == "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a");
}

void test_streaming_and_empty_updates() {
    const std::string payload = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    tona::Sha256 h;
    h.update(nullptr, 0);
    for (size_t i = 0; i < payload.size(); i += 7) {
        h.update(payload.data() + i, std::min<size_t>(7, payload.size() - i));
    }
    h.update(std::string_view{});
    EXPECT(tona::sha256_hex(h.finish()) == tona::sha256_hex(payload));
}

}  // namespace

int main() {
    test_known_vectors();
    test_streaming_and_empty_updates();
    if (g_fails > 0) {
        fprintf(stderr, "%d sha256 test assertion(s) failed\n", g_fails);
        return 1;
    }
    printf("sha256 tests passed\n");
    return 0;
}
