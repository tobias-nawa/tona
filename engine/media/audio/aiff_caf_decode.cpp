// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// AIFF/AIFC and CAF readers: integer and float PCM in any byte order, plus ALAC packets in CAF.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <string>

#include "media/audio/alac_decode.h"
#include "media/audio/container_decode.h"

namespace tona::audio {

namespace {

constexpr size_t kPcmBlockFrames = 4096;

struct PcmLayout {
    uint32_t channels = 0;
    uint32_t bits = 0;
    uint32_t rate = 0;
    bool is_float = false;
    bool little_endian = false;
    bool unsigned8 = false;
};

uint64_t rd(const uint8_t* p, int n) {
    uint64_t v = 0;
    for (int i = 0; i < n; i++) v = (v << 8) | p[i];
    return v;
}

AudioResult<std::vector<float>> failure(AudioErrorKind kind, const char* code, const std::string& msg) {
    AudioResult<std::vector<float>> res;
    res.error = {kind, code, msg};
    return res;
}

AudioResult<std::vector<float>> invalid(const std::string& why) {
    return failure(AudioErrorKind::InvalidInput, "audio_decode_failed", "Could not read the audio file: " + why);
}

bool layout_valid(const PcmLayout& l) {
    if (l.channels < 1 || l.channels > static_cast<uint32_t>(kMaxChannels)) return false;
    if (l.rate < static_cast<uint32_t>(kMinSampleRate) || l.rate > static_cast<uint32_t>(kMaxSampleRate)) return false;
    if (l.is_float) return l.bits == 32 || l.bits == 64;
    return l.bits >= 8 && l.bits <= 32;
}

float read_sample(const uint8_t* p, const PcmLayout& l, uint32_t bytes) {
    uint8_t tmp[8];
    for (uint32_t i = 0; i < bytes; i++) tmp[i] = l.little_endian ? p[bytes - 1 - i] : p[i];  // now big endian
    if (l.is_float) {
        if (bytes == 4) {
            const auto u = static_cast<uint32_t>(rd(tmp, 4));
            float f;
            std::memcpy(&f, &u, 4);
            return f;
        }
        const uint64_t u = rd(tmp, 8);
        double d;
        std::memcpy(&d, &u, 8);
        return static_cast<float>(d);
    }
    const uint64_t raw = rd(tmp, static_cast<int>(bytes));
    if (l.unsigned8) return (static_cast<float>(raw) - 128.0f) / 128.0f;
    const uint64_t sign = 1ULL << (bytes * 8 - 1);
    const auto v = static_cast<int64_t>((raw ^ sign) - sign);
    return static_cast<float>(static_cast<double>(v) / static_cast<double>(sign));
}

AudioResult<std::vector<float>> decode_pcm_block(std::string_view data, const PcmLayout& l, size_t max_out) {
    if (!layout_valid(l)) return invalid("unsupported channel count, sample rate, or sample size");
    const uint32_t bytes = (l.bits + 7) / 8;
    const size_t frame_bytes = static_cast<size_t>(bytes) * l.channels;
    const size_t frames = data.size() / frame_bytes;
    if (frames == 0) return invalid("the file holds no audio samples");
    PcmSink sink(static_cast<int>(l.rate), std::min(max_out, kMaxDecodedSamples));
    std::vector<float> block(kPcmBlockFrames * l.channels);
    const auto* base = reinterpret_cast<const uint8_t*>(data.data());
    for (size_t f = 0; f < frames; f += kPcmBlockFrames) {
        const size_t n = std::min(kPcmBlockFrames, frames - f);
        for (size_t i = 0; i < n * l.channels; i++)
            block[i] = read_sample(base + (f * l.channels + i) * bytes, l, bytes);
        if (!sink.push(block.data(), n, static_cast<int>(l.channels))) {
            AudioResult<std::vector<float>> res;
            res.error = audio_too_long_error();
            return res;
        }
    }
    AudioResult<std::vector<float>> res;
    if (!sink.finish()) {
        res.error = audio_too_long_error();
        return res;
    }
    res.value = std::move(sink.output());
    return res;
}

// 80-bit IEEE extended, as used by the AIFF COMM chunk for the sample rate.
double read_extended(const uint8_t* p) {
    const int exp = static_cast<int>(((p[0] & 0x7FU) << 8) | p[1]);
    const uint64_t mant = rd(p + 2, 8);
    if (exp == 0 && mant == 0) return 0.0;
    if (exp == 0x7FFF) return 0.0;
    return std::ldexp(static_cast<double>(mant), exp - 16383 - 63);
}

// A sample rate of the file as an integer, 0 (refused like any rate out of range) for one that is negative or not a
// number: std::clamp hands a NaN through, and its conversion is undefined.
uint32_t whole_rate(double rate) { return rate > 0.0 ? static_cast<uint32_t>(std::min(rate, 4.0e9)) : 0; }

struct AiffInfo {
    PcmLayout layout;
    std::string comp = "NONE";
    std::string_view ssnd;
    bool have_comm = false;
};

void read_aiff_chunk(std::string_view bytes, std::string_view id, size_t body, size_t avail, bool aifc,
                     AiffInfo& info) {
    const auto* p = reinterpret_cast<const uint8_t*>(bytes.data());
    if (id == "COMM" && avail >= 18) {
        info.layout.channels = static_cast<uint32_t>(rd(p + body, 2));
        info.layout.bits = static_cast<uint32_t>(rd(p + body + 6, 2));
        info.layout.rate = whole_rate(read_extended(p + body + 8));
        if (aifc && avail >= 22) info.comp.assign(bytes.substr(body + 18, 4));
        info.have_comm = true;
    } else if (id == "SSND" && avail >= 8) {
        const uint64_t skip = rd(p + body, 4);
        if (8 + skip <= avail) info.ssnd = bytes.substr(body + 8 + skip, avail - 8 - skip);
    }
}

// Maps the AIFF-C compression tag onto the sample layout; false for codecs this reader does not decode.
bool apply_aiff_compression(const std::string& comp, PcmLayout& l) {
    l.little_endian = comp == "sowt";
    l.is_float = comp == "fl32" || comp == "FL32" || comp == "fl64" || comp == "FL64";
    l.unsigned8 = comp == "raw ";
    const bool plain = comp == "NONE" || comp == "twos" || comp == "sowt" || comp == "in24" || comp == "in32" ||
                       l.unsigned8 || l.is_float;
    if (l.is_float) l.bits = (comp[2] == '3') ? 32 : 64;
    return plain;
}

AudioResult<std::vector<float>> decode_aiff(std::string_view bytes, size_t max_out) {
    const auto* p = reinterpret_cast<const uint8_t*>(bytes.data());
    const bool aifc = bytes.substr(8, 4) == "AIFC";
    AiffInfo info;
    size_t off = 12;
    while (off + 8 <= bytes.size()) {
        const std::string_view id = bytes.substr(off, 4);
        const uint64_t size = rd(p + off + 4, 4);
        const size_t body = off + 8;
        if (size > bytes.size() - body && id != "SSND") return invalid("an AIFF chunk is truncated");
        const auto avail = static_cast<size_t>(std::min<uint64_t>(size, bytes.size() - body));
        read_aiff_chunk(bytes, id, body, avail, aifc, info);
        if (size >= bytes.size() - body) break;
        off = body + static_cast<size_t>(size) + (size & 1U);
    }
    if (!info.have_comm || info.ssnd.empty()) return invalid("the AIFF file has no format or sound data chunk");
    if (!apply_aiff_compression(info.comp, info.layout)) {
        return failure(AudioErrorKind::UnsupportedFormat, "unsupported_audio_format",
                       "Unsupported AIFF compression '" + info.comp + "'. Convert the file to WAV, FLAC, or MP3.");
    }
    return decode_pcm_block(info.ssnd, info.layout, max_out);
}

struct CafInfo {
    PcmLayout layout;
    std::string format;
    uint32_t frames_per_packet = 0;
    uint32_t bytes_per_packet = 0;
    std::string_view cookie;
    std::string_view pakt;
    std::string_view data;
    bool have_desc = false;
};

bool parse_caf(std::string_view bytes, CafInfo& info, std::string& why) {
    const auto* p = reinterpret_cast<const uint8_t*>(bytes.data());
    size_t off = 8;
    while (off + 12 <= bytes.size()) {
        const std::string_view id = bytes.substr(off, 4);
        const int64_t size = static_cast<int64_t>(rd(p + off + 4, 8));
        const size_t body = off + 12;
        const uint64_t room = bytes.size() - body;
        const bool to_end = size < 0;
        if (!to_end && static_cast<uint64_t>(size) > room && id != "data") {
            why = "a CAF chunk is truncated";
            return false;
        }
        const size_t len = to_end ? static_cast<size_t>(room)
                                  : static_cast<size_t>(std::min<uint64_t>(static_cast<uint64_t>(size), room));
        const std::string_view payload = bytes.substr(body, len);
        if (id == "desc" && len >= 32) {
            info.layout.rate = whole_rate(std::bit_cast<double>(rd(p + body, 8)));
            info.format.assign(bytes.substr(body + 8, 4));
            const auto flags = static_cast<uint32_t>(rd(p + body + 12, 4));
            info.bytes_per_packet = static_cast<uint32_t>(rd(p + body + 16, 4));
            info.frames_per_packet = static_cast<uint32_t>(rd(p + body + 20, 4));
            info.layout.channels = static_cast<uint32_t>(rd(p + body + 24, 4));
            info.layout.bits = static_cast<uint32_t>(rd(p + body + 28, 4));
            info.layout.is_float = (flags & 1U) != 0;
            info.layout.little_endian = (flags & 2U) != 0;
            info.have_desc = true;
        } else if (id == "kuki") {
            info.cookie = payload;
        } else if (id == "pakt") {
            info.pakt = payload;
        } else if (id == "data" && len >= 4) {
            info.data = payload.substr(4);  // skip the edit count
        }
        if (to_end) break;
        off = body + static_cast<size_t>(size);
    }
    if (!info.have_desc || info.data.empty()) {
        why = "the CAF file has no format description or audio data";
        return false;
    }
    return true;
}

// 'pakt' chunk: 8-byte packet count, 8-byte valid frames, 4 priming, 4 remainder, then one varint size per packet.
bool caf_alac_packets(const CafInfo& info, std::vector<std::string_view>& out) {
    if (info.pakt.size() < 24) return false;
    const auto* p = reinterpret_cast<const uint8_t*>(info.pakt.data());
    const uint64_t count = rd(p, 8);
    if (count == 0 || count > info.pakt.size()) return false;
    size_t pos = 24;
    size_t data_off = 0;
    out.reserve(static_cast<size_t>(count));
    for (uint64_t i = 0; i < count; i++) {
        uint64_t size = 0;
        int guard = 0;
        bool more = true;
        while (more) {
            if (pos >= info.pakt.size() || ++guard > 5) return false;
            const uint8_t b = p[pos++];
            size = (size << 7) | (b & 0x7FU);
            more = (b & 0x80U) != 0;
        }
        if (size == 0 || size > info.data.size() - data_off) return false;
        out.push_back(info.data.substr(data_off, static_cast<size_t>(size)));
        data_off += static_cast<size_t>(size);
    }
    return true;
}

AudioResult<std::vector<float>> decode_caf(std::string_view bytes, size_t max_out) {
    CafInfo info;
    std::string why;
    if (!parse_caf(bytes, info, why)) return invalid(why);
    if (info.format == "lpcm") {
        info.layout.unsigned8 = false;
        return decode_pcm_block(info.data, info.layout, max_out);
    }
    if (info.format == "alac") {
        std::vector<std::string_view> packets;
        if (!caf_alac_packets(info, packets)) return invalid("the CAF packet table is missing or damaged");
        return decode_alac_packets_pcm16k(info.cookie, packets, max_out);
    }
    if (info.format == "aac ") {
        return failure(aac_unsupported_error().kind, "unsupported_audio_format",
                       "AAC in a CAF file is not readable here. Convert the file to WAV, FLAC, or MP3.");
    }
    return failure(AudioErrorKind::UnsupportedFormat, "unsupported_audio_format",
                   "Unsupported CAF codec '" + info.format + "'. Convert the file to WAV, FLAC, or MP3.");
}

}  // namespace

AudioResult<std::vector<float>> decode_aiff_caf_pcm16k(std::string_view bytes, size_t max_output_samples) {
    if (bytes.starts_with("caff")) return decode_caf(bytes, max_output_samples);
    if (bytes.size() >= 12 && bytes.starts_with("FORM")) return decode_aiff(bytes, max_output_samples);
    return invalid("this is not an AIFF or CAF file");
}

}  // namespace tona::audio
