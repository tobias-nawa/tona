// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// SHA-256 (FIPS 180-4) shared across engine/base, server, media, update, and installer.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace tona {

using Sha256Digest = std::array<uint8_t, 32>;

class Sha256 {
public:
    Sha256();
    void update(const void* data, size_t n);
    void update(std::string_view data) { update(data.data(), data.size()); }
    Sha256Digest finish();

private:
    void block(const uint8_t* p);
    uint32_t h_[8];
    uint8_t buf_[64];
    size_t fill_ = 0;
    uint64_t total_ = 0;
};

inline Sha256Digest sha256(const void* data, size_t n) {
    Sha256 s;
    s.update(data, n);
    return s.finish();
}

inline Sha256Digest sha256(std::string_view data) { return sha256(data.data(), data.size()); }

std::string sha256_hex(const Sha256Digest& digest);

inline std::string sha256_hex(const void* data, size_t n) { return sha256_hex(sha256(data, n)); }

inline std::string sha256_hex(std::string_view data) { return sha256_hex(sha256(data)); }

}  // namespace tona
