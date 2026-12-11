// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Crypto helpers for the updater: shared SHA-256 from base/sha256.h, plus OpenSSL 3 (EVP) wrappers for BLAKE2b-512,
// Ed25519 verification, strict Base64, and hex.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "base/sha256.h"

namespace tona::update {

using Bytes = std::vector<uint8_t>;
using tona::Sha256;
using tona::Sha256Digest;

std::array<uint8_t, 64> blake2b512(std::string_view data);

// True only for a valid signature. A key or signature of the wrong length is simply false.
bool ed25519_verify(const std::array<uint8_t, 32>& pub, std::string_view message, const std::array<uint8_t, 64>& sig);

// Standard alphabet, mandatory padding, no whitespace, canonical (unused trailing bits are zero). nullopt otherwise.
std::optional<Bytes> base64_decode_strict(std::string_view text);

std::string to_hex(const uint8_t* data, size_t n);
// Exactly `len` characters of [0-9a-f]
bool is_lower_hex(std::string_view s, size_t len);

// Cryptographically random bytes from the kernel; throws if it fails
void random_bytes(uint8_t* out, size_t n);

}  // namespace tona::update
