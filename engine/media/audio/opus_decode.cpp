// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Bounded RFC 3533 / RFC 7845 Ogg Opus page demuxer and in-process libopus streaming decoder.
#include "media/audio/opus_decode.h"

#include <opus_multistream.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace tona::audio {

namespace {

constexpr int kOpusSampleRate = 48000;
constexpr int kOpusMaxChannels = 8;
constexpr int kOpusMaxFrameSamples = 5760;  // 120 ms at 48 kHz (RFC 6716 maximum packet duration)
constexpr size_t kMaxHeadPacketBytes = 1024;
constexpr size_t kMaxTagsPacketBytes = 16ULL << 20;  // 16 MiB skipped without heap allocation
constexpr size_t kMaxAudioPacketBytes = 256ULL << 10;

constexpr uint8_t kOggFlagContinued = 0x01;
constexpr uint8_t kOggFlagBos = 0x02;
constexpr uint8_t kOggFlagEos = 0x04;

uint16_t read_u16_le(const uint8_t* p) { return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8)); }

int16_t read_s16_le(const uint8_t* p) { return static_cast<int16_t>(read_u16_le(p)); }

uint32_t read_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

int64_t read_i64_le(const uint8_t* p) {
    const uint64_t lo = read_u32_le(p);
    const uint64_t hi = read_u32_le(p + 4);
    return static_cast<int64_t>(lo | (hi << 32));
}

struct OggPage {
    const uint8_t* segments = nullptr;
    const uint8_t* payload = nullptr;
    size_t seg_count = 0;
    size_t payload_size = 0;
    int64_t granule_pos = -1;
    uint32_t serial = 0;
    uint8_t header_type = 0;
};

bool read_next_page(const uint8_t* data, size_t size, size_t& pos, OggPage& page) {
    if (size < 27 || pos > size - 27) return false;
    if (std::memcmp(data + pos, "OggS", 4) != 0) return false;
    if (data[pos + 4] != 0) return false;  // RFC 3533 stream_structure_version must be 0
    const size_t seg_count = data[pos + 26];
    if (pos + 27 + seg_count > size) return false;
    const uint8_t* segs = data + pos + 27;
    size_t payload_size = 0;
    for (size_t i = 0; i < seg_count; i++) payload_size += segs[i];
    if (payload_size > size - (pos + 27 + seg_count)) return false;

    page.header_type = data[pos + 5];
    page.granule_pos = read_i64_le(data + pos + 6);
    page.serial = read_u32_le(data + pos + 14);
    page.segments = segs;
    page.seg_count = seg_count;
    page.payload = segs + seg_count;
    page.payload_size = payload_size;
    pos += 27 + seg_count + payload_size;
    return true;
}

struct OpusHead {
    int channels = 0;
    uint16_t pre_skip = 0;
    float output_gain = 1.0f;
    int streams = 0;
    int coupled = 0;
    std::array<unsigned char, kOpusMaxChannels> mapping{};
};

bool parse_family1_mapping(const uint8_t* pkt, size_t len, OpusHead& out, std::string& err) {
    if (len < 21U + static_cast<size_t>(out.channels)) {
        err = "Truncated OpusHead channel mapping";
        return false;
    }
    out.streams = pkt[19];
    out.coupled = pkt[20];
    if (out.streams <= 0 || out.coupled > out.streams || out.streams + out.coupled > 255) {
        err = "Invalid OpusHead multistream configuration";
        return false;
    }
    const int max_idx = out.streams + out.coupled;
    for (int c = 0; c < out.channels; c++) {
        const uint8_t m = pkt[21 + c];
        if (m != 255 && static_cast<int>(m) >= max_idx) {
            err = "OpusHead channel mapping index out of bounds";
            return false;
        }
        out.mapping[static_cast<size_t>(c)] = m;
    }
    return true;
}

bool parse_opus_head(const uint8_t* pkt, size_t len, OpusHead& out, std::string& err) {
    if (len < 19 || std::memcmp(pkt, "OpusHead", 8) != 0) {
        err = "Missing or truncated OpusHead header";
        return false;
    }
    const uint8_t version = pkt[8];
    // RFC 7845 section 5.1: major version is the upper nibble (0); minor versions 1..15 are compatible.
    if (version == 0 || (version & 0xF0U) != 0) {
        err = "Unsupported OpusHead version";
        return false;
    }
    const int channels = pkt[9];
    if (channels < 1 || channels > kOpusMaxChannels) {
        err = "OGG Opus channel count is out of range (1..8)";
        return false;
    }
    out.channels = channels;
    out.pre_skip = read_u16_le(pkt + 10);
    const int16_t gain_q78 = read_s16_le(pkt + 16);
    out.output_gain =
        (gain_q78 == 0) ? 1.0f : static_cast<float>(std::pow(10.0, static_cast<double>(gain_q78) / 5120.0));
    const uint8_t family = pkt[18];
    if (family == 0) {
        if (channels > 2) {
            err = "OpusHead mapping family 0 supports only 1 or 2 channels";
            return false;
        }
        out.streams = 1;
        out.coupled = (channels == 2) ? 1 : 0;
        out.mapping[0] = 0;
        out.mapping[1] = 1;
        return true;
    }
    if (family == 1) return parse_family1_mapping(pkt, len, out, err);
    err = "Unsupported OpusHead channel mapping family";
    return false;
}

void mix_with_gain_to_mono(const float* src, size_t frames, int channels, float gain, std::vector<float>& mono_out) {
    mono_out.resize(frames);
    const float inv_ch = 1.0f / static_cast<float>(channels);
    const auto ch = static_cast<size_t>(channels);
    for (size_t i = 0; i < frames; i++) {
        float sum = 0.0f;
        const float* frame = src + i * ch;
        for (size_t c = 0; c < ch; c++) {
            const float s = frame[c];
            sum += std::isfinite(s) ? s : 0.0f;
        }
        const float scaled = (sum * inv_ch) * gain;
        mono_out[i] = std::isfinite(scaled) ? std::clamp(scaled, -1.0f, 1.0f) : 0.0f;
    }
}

struct OpusMsDeleter {
    void operator()(OpusMSDecoder* p) const { opus_multistream_decoder_destroy(p); }
};

class OpusStreamDecoder {
public:
    explicit OpusStreamDecoder(size_t max_output_samples)
        : resampler_(kOpusSampleRate, kTargetSampleRate, std::min(max_output_samples, kMaxDecodedSamples)) {}

    AudioResult<std::vector<float>> decode(std::string_view bytes) {
        AudioResult<std::vector<float>> res;
        const auto* raw = reinterpret_cast<const uint8_t*>(bytes.data());
        size_t pos = 0;
        OggPage page;
        while (stage_ != Stage::Done && read_next_page(raw, bytes.size(), pos, page)) {
            if (!handle_page(page, res.error)) return res;
        }
        if (stage_ == Stage::NeedHead || stage_ == Stage::NeedTags) {
            res.error = {AudioErrorKind::InvalidInput, "audio_decode_failed",
                         "OGG Opus stream is missing required OpusHead or OpusTags header"};
            return res;
        }
        if (resampler_.overflowed() || !resampler_.finish()) {
            res.error = {AudioErrorKind::PayloadTooLarge, "audio_too_long",
                         "OGG Opus audio exceeds maximum supported duration"};
            return res;
        }
        if (resampler_.output().empty()) {
            res.error = {AudioErrorKind::InvalidInput, "audio_decode_failed",
                         "OGG Opus audio contains no decodable samples"};
            return res;
        }
        // Clamp after Lanczos-3 resampling so Gibbs ringing on clipped waveforms stays within [-1.0, 1.0].
        for (float& s : resampler_.output()) s = std::isfinite(s) ? std::clamp(s, -1.0f, 1.0f) : 0.0f;
        res.value = std::move(resampler_.output());
        return res;
    }

private:
    enum class Stage { NeedHead, NeedTags, Audio, Done };

    bool handle_page(const OggPage& page, AudioError& err) {
        if (stage_ == Stage::NeedHead) return process_head_page(page, err);
        if (page.serial != serial_) return true;  // Ignore interleaved pages from other logical bitstreams
        if (stage_ == Stage::NeedTags) return process_tags_page(page, err);
        return process_audio_page(page, err);
    }

    bool process_head_page(const OggPage& page, AudioError& err) {
        if ((page.header_type & kOggFlagBos) == 0 || (page.header_type & kOggFlagContinued) != 0) {
            err = {AudioErrorKind::InvalidInput, "audio_decode_failed", "OGG Opus stream missing BOS header page"};
            return false;
        }
        std::vector<uint8_t> head_pkt;
        size_t off = 0;
        bool completed = false;
        for (size_t i = 0; i < page.seg_count; i++) {
            const uint8_t len = page.segments[i];
            if (head_pkt.size() + len > kMaxHeadPacketBytes) {
                err = {AudioErrorKind::InvalidInput, "audio_decode_failed", "OpusHead packet exceeds size limit"};
                return false;
            }
            head_pkt.insert(head_pkt.end(), page.payload + off, page.payload + off + len);
            off += len;
            if (len < 255) {
                completed = true;
                break;
            }
        }
        std::string parse_err;
        if (!completed || !parse_opus_head(head_pkt.data(), head_pkt.size(), head_, parse_err)) {
            err = {AudioErrorKind::InvalidInput, "audio_decode_failed",
                   parse_err.empty() ? "Truncated OpusHead packet" : parse_err};
            return false;
        }
        int opus_err = OPUS_OK;
        dec_.reset(opus_multistream_decoder_create(kOpusSampleRate, head_.channels, head_.streams, head_.coupled,
                                                   head_.mapping.data(), &opus_err));
        if (!dec_ || opus_err != OPUS_OK) {
            err = {AudioErrorKind::InvalidInput, "audio_decode_failed", "Could not initialize Opus decoder"};
            return false;
        }
        serial_ = page.serial;
        skip_remaining_ = head_.pre_skip;
        pcm_.resize(static_cast<size_t>(kOpusMaxFrameSamples) * static_cast<size_t>(head_.channels));
        stage_ = ((page.header_type & kOggFlagEos) != 0) ? Stage::Done : Stage::NeedTags;
        return true;
    }

    bool process_tags_page(const OggPage& page, AudioError& err) {
        const bool continued = (page.header_type & kOggFlagContinued) != 0;
        if ((tags_seen_ == 0 && continued) || (tags_seen_ > 0 && !continued)) {
            err = {AudioErrorKind::InvalidInput, "audio_decode_failed", "Invalid Ogg continuation in OpusTags header"};
            return false;
        }
        size_t off = 0;
        for (size_t i = 0; i < page.seg_count; i++) {
            const uint8_t len = page.segments[i];
            if (tags_seen_ + len > kMaxTagsPacketBytes) {
                err = {AudioErrorKind::InvalidInput, "audio_decode_failed", "OpusTags header exceeds size limit"};
                return false;
            }
            if (tags_seen_ < tags_magic_.size()) {
                const size_t take = std::min<size_t>(len, tags_magic_.size() - tags_seen_);
                std::memcpy(tags_magic_.data() + tags_seen_, page.payload + off, take);
            }
            tags_seen_ += len;
            off += len;
            if (len < 255) {
                if (tags_seen_ < tags_magic_.size() || std::memcmp(tags_magic_.data(), "OpusTags", 8) != 0) {
                    err = {AudioErrorKind::InvalidInput, "audio_decode_failed", "Missing OpusTags header magic"};
                    return false;
                }
                stage_ = ((page.header_type & kOggFlagEos) != 0) ? Stage::Done : Stage::Audio;
                return true;
            }
        }
        if ((page.header_type & kOggFlagEos) != 0) {
            err = {AudioErrorKind::InvalidInput, "audio_decode_failed", "Truncated OpusTags header before EOS"};
            return false;
        }
        return true;
    }

    bool decode_audio_packet(bool is_eos, int64_t page_granule, AudioError& err) {
        const int n = opus_multistream_decode_float(dec_.get(), packet_.data(), static_cast<opus_int32>(packet_.size()),
                                                    pcm_.data(), kOpusMaxFrameSamples, 0);
        if (n <= 0) {
            err = {AudioErrorKind::InvalidInput, "audio_decode_failed", "Could not decode OGG Opus audio packet"};
            return false;
        }
        const uint64_t decoded_before = decoded_total_;
        decoded_total_ += static_cast<uint64_t>(n);
        const uint64_t trim_start = std::min<uint64_t>(skip_remaining_, static_cast<uint64_t>(n));
        skip_remaining_ -= trim_start;

        const uint64_t emit_start = decoded_before + trim_start;
        uint64_t emit_end = decoded_total_;
        if (is_eos && page_granule >= 0) {
            emit_end = std::min<uint64_t>(emit_end, static_cast<uint64_t>(page_granule));
        }
        if (emit_end <= emit_start) return true;

        const size_t keep = static_cast<size_t>(emit_end - emit_start);
        const float* start_ptr = pcm_.data() + trim_start * static_cast<size_t>(head_.channels);
        mix_with_gain_to_mono(start_ptr, keep, head_.channels, head_.output_gain, mono_);
        if (!resampler_.push(mono_.data(), mono_.size())) {
            err = {AudioErrorKind::PayloadTooLarge, "audio_too_long",
                   "OGG Opus audio exceeds maximum supported duration"};
            return false;
        }
        return true;
    }

    bool process_audio_page(const OggPage& page, AudioError& err) {
        const bool continued = (page.header_type & kOggFlagContinued) != 0;
        const bool is_eos = (page.header_type & kOggFlagEos) != 0;
        bool drop_orphan = false;
        if (continued && !in_packet_) {
            drop_orphan = true;
        } else if (!continued && in_packet_) {
            packet_.clear();
            in_packet_ = false;
        }
        size_t off = 0;
        for (size_t i = 0; i < page.seg_count; i++) {
            const uint8_t len = page.segments[i];
            if (drop_orphan) {
                off += len;
                if (len < 255) drop_orphan = false;
                continue;
            }
            if (packet_.size() + len > kMaxAudioPacketBytes) {
                err = {AudioErrorKind::InvalidInput, "audio_decode_failed", "OGG Opus packet exceeds size limit"};
                return false;
            }
            packet_.insert(packet_.end(), page.payload + off, page.payload + off + len);
            off += len;
            if (len < 255) {
                const bool has_data = !packet_.empty();
                if (has_data && !decode_audio_packet(is_eos, page.granule_pos, err)) return false;
                packet_.clear();
                in_packet_ = false;
            } else {
                in_packet_ = true;
            }
        }
        if (is_eos) stage_ = Stage::Done;
        return true;
    }

    Stage stage_ = Stage::NeedHead;
    OpusHead head_{};
    uint32_t serial_ = 0;
    std::array<uint8_t, 8> tags_magic_{};
    size_t tags_seen_ = 0;
    std::unique_ptr<OpusMSDecoder, OpusMsDeleter> dec_;
    StreamingResampler resampler_;
    std::vector<uint8_t> packet_;
    std::vector<float> pcm_;
    std::vector<float> mono_;
    bool in_packet_ = false;
    uint64_t skip_remaining_ = 0;
    uint64_t decoded_total_ = 0;
};

}  // namespace

AudioResult<std::vector<float>> decode_opus_pcm16k(std::string_view bytes, size_t max_output_samples) {
    OpusStreamDecoder decoder(max_output_samples);
    return decoder.decode(bytes);
}

}  // namespace tona::audio
