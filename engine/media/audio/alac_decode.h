// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Apple Lossless (ALAC) packet decoder. Apple released the format and its reference code under the Apache License 2.0
// (2011); this decoder is written from the public bitstream layout and checked against reference encodings.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace tona::audio {

// The 24-byte ALACSpecificConfig that follows the 'alac' atom header (all fields big endian).
struct AlacConfig {
    uint32_t frame_length = 0;  // samples per channel in a full packet
    uint8_t bit_depth = 0;      // 16, 20, 24, or 32
    uint8_t pb = 0;             // rice history multiplier
    uint8_t mb = 0;             // rice initial history
    uint8_t kb = 0;             // rice parameter limit
    uint8_t channels = 0;
    uint32_t sample_rate = 0;
};

constexpr uint32_t kAlacMaxFrameLength = 1U << 16;
constexpr int kAlacMaxChannels = 8;

// Finds and validates the config inside an MP4 'alac' sample-entry box payload or a CAF 'kuki' chunk (both may wrap the
// config in 'frma'/'alac' atoms). Returns false when no sane config is present.
bool parse_alac_cookie(std::string_view cookie, AlacConfig& out);

class AlacDecoder {
public:
    explicit AlacDecoder(const AlacConfig& cfg);

    // Decodes one packet into interleaved integers of cfg.bit_depth significant bits. Returns false on a malformed or
    // truncated packet (the output of that packet is then unspecified and must be dropped).
    bool decode_packet(std::string_view packet, std::vector<int32_t>& interleaved, size_t& frames);

    const AlacConfig& config() const { return cfg_; }

private:
    AlacConfig cfg_;
    std::vector<int32_t> err_[2];
    std::vector<int32_t> out_[2];
    std::vector<uint32_t> extra_[2];
};

}  // namespace tona::audio
