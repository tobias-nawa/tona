// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// SHA-256 (FIPS 180-4) for the pixel hash of image spans in prompt-cache keys. A 64-bit hash would let a crafted image
// collide with another one and take over its cache entry; the digest here is collision resistant.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace tona::vision {

using Digest = std::array<uint8_t, 32>;

class Sha256 {
public:
    Sha256();
    void update(const void* data, size_t n);
    Digest finish();

private:
    void block(const uint8_t* p);
    uint32_t h_[8];
    uint8_t buf_[64];
    size_t fill_ = 0;
    uint64_t total_ = 0;
};

inline Digest sha256(const void* data, size_t n) {
    Sha256 s;
    s.update(data, n);
    return s.finish();
}

}  // namespace tona::vision
