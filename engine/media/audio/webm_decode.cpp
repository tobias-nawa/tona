// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Bounded WebM/Matroska reader for Opus audio (what browsers record) feeding libopus directly. Reads the first Opus
// audio track, accepts unknown-size Segment and Cluster elements (live recordings), and stops quietly at a truncated
// tail. Lacing, other codecs, and channel mapping families above 0 are refused with a plain message.
#include <opus.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>

#include "media/audio/container_decode.h"

namespace tona::audio {

namespace {

constexpr uint32_t kIdEbml = 0x1A45DFA3;
constexpr uint32_t kIdSegment = 0x18538067;
constexpr uint32_t kIdTracks = 0x1654AE6B;
constexpr uint32_t kIdCluster = 0x1F43B675;
constexpr uint32_t kIdTrackEntry = 0xAE;
constexpr uint32_t kIdTrackNumber = 0xD7;
constexpr uint32_t kIdTrackType = 0x83;
constexpr uint32_t kIdCodecId = 0x86;
constexpr uint32_t kIdCodecPrivate = 0x63A2;
constexpr uint32_t kIdSimpleBlock = 0xA3;
constexpr uint32_t kIdBlockGroup = 0xA0;
constexpr uint32_t kIdBlock = 0xA1;
constexpr uint64_t kUnknownSize = ~0ULL;
constexpr size_t kMaxPacketBytes = 256U << 10;
constexpr int kOpusRate = 48000;
constexpr int kOpusMaxFrame = 5760;  // 120 ms at 48 kHz

struct Elem {
    uint32_t id = 0;
    uint64_t size = 0;  // kUnknownSize when the writer did not know it
    size_t header = 0;
};

bool read_id(std::string_view d, size_t pos, uint32_t& id, size_t& len) {
    if (pos >= d.size()) return false;
    const auto b = static_cast<uint8_t>(d[pos]);
    len = static_cast<size_t>(__builtin_clz(static_cast<unsigned>(b) << 24 | 0x00FFFFFFU)) + 1;
    if (b == 0 || len > 4 || pos + len > d.size()) return false;
    id = 0;
    for (size_t i = 0; i < len; i++) id = (id << 8) | static_cast<uint8_t>(d[pos + i]);
    return true;
}

bool read_size(std::string_view d, size_t pos, uint64_t& size, size_t& len) {
    if (pos >= d.size()) return false;
    const auto b = static_cast<uint8_t>(d[pos]);
    if (b == 0) return false;
    len = static_cast<size_t>(__builtin_clz(static_cast<unsigned>(b) << 24 | 0x00FFFFFFU)) + 1;
    if (len > 8 || pos + len > d.size()) return false;
    uint64_t v = b & (0xFFU >> len);
    bool all_ones = v == (0xFFU >> len);
    for (size_t i = 1; i < len; i++) {
        const auto c = static_cast<uint8_t>(d[pos + i]);
        v = (v << 8) | c;
        all_ones = all_ones && c == 0xFF;
    }
    size = all_ones ? kUnknownSize : v;
    return true;
}

bool read_elem(std::string_view d, size_t pos, Elem& e) {
    size_t il = 0;
    size_t sl = 0;
    if (!read_id(d, pos, e.id, il) || !read_size(d, pos + il, e.size, sl)) return false;
    e.header = il + sl;
    return true;
}

uint64_t read_uint(std::string_view d) {
    uint64_t v = 0;
    for (size_t i = 0; i < d.size() && i < 8; i++) v = (v << 8) | static_cast<uint8_t>(d[i]);
    return v;
}

struct OpusTrack {
    uint64_t number = 0;
    bool found = false;
    bool other_audio = false;
    std::string other_codec;
    int channels = 0;
    unsigned pre_skip = 0;
    float gain = 1.0f;
};

bool parse_opus_head(std::string_view cp, OpusTrack& t, std::string& why) {
    if (cp.size() < 19 || !cp.starts_with("OpusHead")) {
        why = "the Opus track has no OpusHead settings";
        return false;
    }
    const auto* p = reinterpret_cast<const uint8_t*>(cp.data());
    t.channels = p[9];
    t.pre_skip = static_cast<unsigned>(p[10] | (p[11] << 8));
    const auto g = static_cast<int16_t>(static_cast<uint16_t>(p[16] | (p[17] << 8)));
    t.gain = g == 0 ? 1.0f : static_cast<float>(std::pow(10.0, static_cast<double>(g) / 5120.0));
    if (p[18] != 0 || t.channels < 1 || t.channels > 2) {
        why = "only mono and stereo Opus (channel mapping family 0) is supported in WebM";
        return false;
    }
    return true;
}

// Reads one TrackEntry. Returns true when it was the Opus audio track (stored in `t`).
bool read_track_entry(std::string_view body, OpusTrack& t, std::string& why) {
    uint64_t number = 0;
    uint64_t type = 0;
    std::string codec;
    std::string_view priv;
    size_t pos = 0;
    Elem e;
    while (pos < body.size() && read_elem(body, pos, e)) {
        if (e.size == kUnknownSize || e.size > body.size() - pos - e.header) break;
        const std::string_view v = body.substr(pos + e.header, static_cast<size_t>(e.size));
        if (e.id == kIdTrackNumber)
            number = read_uint(v);
        else if (e.id == kIdTrackType)
            type = read_uint(v);
        else if (e.id == kIdCodecId)
            codec.assign(v);
        else if (e.id == kIdCodecPrivate)
            priv = v;
        pos += e.header + static_cast<size_t>(e.size);
    }
    if (type != 2 || t.found) return false;
    if (codec != "A_OPUS") {
        if (!t.other_audio) t.other_codec = codec;
        t.other_audio = true;
        return false;
    }
    if (!parse_opus_head(priv, t, why)) return false;
    t.number = number;
    t.found = true;
    return true;
}

bool read_tracks(std::string_view body, OpusTrack& t, std::string& why) {
    size_t pos = 0;
    Elem e;
    while (pos < body.size() && read_elem(body, pos, e)) {
        if (e.size == kUnknownSize || e.size > body.size() - pos - e.header) break;
        if (e.id == kIdTrackEntry &&
            !read_track_entry(body.substr(pos + e.header, static_cast<size_t>(e.size)), t, why) && !why.empty()) {
            return false;
        }
        pos += e.header + static_cast<size_t>(e.size);
    }
    return true;
}

struct OpusFree {
    void operator()(OpusDecoder* d) const { opus_decoder_destroy(d); }
};

class Decoder {
public:
    Decoder(const OpusTrack& t, size_t max_out)
        : track_(t), resampler_(kOpusRate, kTargetSampleRate, max_out), skip_(t.pre_skip) {
        int err = OPUS_OK;
        dec_.reset(opus_decoder_create(kOpusRate, t.channels, &err));
        ok_ = dec_ && err == OPUS_OK;
        pcm_.resize(static_cast<size_t>(kOpusMaxFrame) * static_cast<size_t>(t.channels));
    }
    bool ok() const { return ok_; }
    bool overflowed() const { return resampler_.overflowed(); }

    // Returns false when the stream must stop (decode error or output cap).
    bool packet(std::string_view data) {
        const int n = opus_decode_float(dec_.get(), reinterpret_cast<const unsigned char*>(data.data()),
                                        static_cast<opus_int32>(data.size()), pcm_.data(), kOpusMaxFrame, 0);
        if (n <= 0) return true;  // a damaged packet is skipped, like a lost one
        size_t first = std::min<size_t>(skip_, static_cast<size_t>(n));
        skip_ -= first;
        const size_t keep = static_cast<size_t>(n) - first;
        mono_.resize(keep);
        const auto ch = static_cast<size_t>(track_.channels);
        for (size_t i = 0; i < keep; i++) {
            float sum = 0.0f;
            for (size_t c = 0; c < ch; c++) {
                const float s = pcm_[(first + i) * ch + c];
                sum += std::isfinite(s) ? s : 0.0f;
            }
            mono_[i] = std::clamp(sum / static_cast<float>(ch) * track_.gain, -1.0f, 1.0f);
        }
        decoded_ += keep;
        return resampler_.push(mono_.data(), mono_.size());
    }
    bool finish() { return resampler_.finish(); }
    std::vector<float>& output() { return resampler_.output(); }
    uint64_t decoded() const { return decoded_; }

private:
    OpusTrack track_;
    std::unique_ptr<OpusDecoder, OpusFree> dec_;
    StreamingResampler resampler_;
    std::vector<float> pcm_;
    std::vector<float> mono_;
    size_t skip_ = 0;
    uint64_t decoded_ = 0;
    bool ok_ = false;
};

// Handles a (Simple)Block payload of the chosen track. Returns false to stop.
bool handle_block(std::string_view b, const OpusTrack& t, Decoder& dec, std::string& why) {
    size_t tl = 0;
    uint64_t number = 0;
    if (!read_size(b, 0, number, tl) || b.size() < tl + 3) return true;
    if (number != t.number) return true;
    const auto flags = static_cast<uint8_t>(b[tl + 2]);
    if ((flags & 0x06U) != 0) {
        why = "this WebM file uses laced audio blocks, which Tona does not read";
        return false;
    }
    const std::string_view payload = b.substr(tl + 3);
    if (payload.empty() || payload.size() > kMaxPacketBytes) return true;
    return dec.packet(payload);
}

bool is_top_level(uint32_t id) {
    return id == kIdCluster || id == kIdTracks || id == 0x1C53BB6B || id == 0x1254C367 || id == 0x114D9B74 ||
           id == 0x1549A966 || id == 0x1043A770 || id == 0x1941A469 || id == kIdSegment || id == kIdEbml;
}

AudioResult<std::vector<float>> fail(AudioErrorKind kind, const char* code, std::string msg) {
    AudioResult<std::vector<float>> r;
    r.error = {kind, code, std::move(msg)};
    return r;
}

struct Walk {
    std::string_view d;
    OpusTrack track;
    std::string why;
    bool stop = false;
};

// A BlockGroup holds one Block next to timing data. Returns false to stop.
bool handle_block_group(std::string_view body, const OpusTrack& t, Decoder& dec, std::string& why) {
    size_t p = 0;
    Elem c;
    while (p < body.size() && read_elem(body, p, c) && c.size != kUnknownSize && c.size <= body.size() - p - c.header) {
        if (c.id == kIdBlock && !handle_block(body.substr(p + c.header, static_cast<size_t>(c.size)), t, dec, why)) {
            return false;
        }
        p += c.header + static_cast<size_t>(c.size);
    }
    return true;
}

// Walks the children of a Cluster starting at `pos` until `end` (or the next top-level element when unknown).
size_t walk_cluster(Walk& w, Decoder& dec, size_t pos, size_t end, bool unknown) {
    Elem e;
    while (pos < end && read_elem(w.d, pos, e)) {
        if (unknown && is_top_level(e.id)) return pos;
        if (e.size == kUnknownSize || e.size > w.d.size() - pos - e.header) return w.d.size();  // truncated tail
        const std::string_view body = w.d.substr(pos + e.header, static_cast<size_t>(e.size));
        bool go = true;
        if (e.id == kIdSimpleBlock) go = handle_block(body, w.track, dec, w.why);
        if (e.id == kIdBlockGroup) go = handle_block_group(body, w.track, dec, w.why);
        if (!go) {
            w.stop = true;
            return w.d.size();
        }
        pos += e.header + static_cast<size_t>(e.size);
    }
    return pos;
}

}  // namespace

namespace {

struct SegmentPos {
    size_t begin = 0;
    size_t end = 0;
};

// Finds the Segment after the EBML header.
bool find_segment(std::string_view bytes, SegmentPos& seg, std::string& why) {
    Elem e;
    if (!read_elem(bytes, 0, e) || e.id != kIdEbml) {
        why = "This is not a WebM or Matroska file.";
        return false;
    }
    if (e.size == kUnknownSize || e.size > bytes.size() - e.header) {
        why = "The WebM header is damaged.";
        return false;
    }
    const size_t pos = e.header + static_cast<size_t>(e.size);
    if (!read_elem(bytes, pos, e) || e.id != kIdSegment) {
        why = "The WebM file has no segment.";
        return false;
    }
    seg.begin = pos + e.header;
    seg.end = (e.size == kUnknownSize || e.size > bytes.size() - seg.begin) ? bytes.size()
                                                                            : seg.begin + static_cast<size_t>(e.size);
    return true;
}

// Reads the Tracks element and creates the decoder when it holds an Opus track. Returns an error text.
std::string open_decoder(Walk& w, std::string_view tracks, std::unique_ptr<Decoder>& dec, size_t limit) {
    if (!read_tracks(tracks, w.track, w.why)) return "Unsupported WebM audio: " + w.why + ".";
    if (!w.track.found) return {};
    dec = std::make_unique<Decoder>(w.track, limit);
    return dec->ok() ? std::string() : "Could not initialize the Opus decoder.";
}

// Reads Tracks (creating the decoder for the Opus track) and Clusters. Returns an error text, empty when fine.
std::string scan_segment(Walk& w, const SegmentPos& seg, std::unique_ptr<Decoder>& dec, size_t limit) {
    size_t pos = seg.begin;
    Elem e;
    while (pos < seg.end && read_elem(w.d, pos, e)) {
        const bool unknown = e.size == kUnknownSize;
        if (e.id == kIdCluster) {
            if (!dec) break;
            const size_t body = pos + e.header;
            const size_t end = (unknown || e.size > seg.end - body) ? seg.end : body + static_cast<size_t>(e.size);
            pos = walk_cluster(w, *dec, body, end, unknown);
            if (w.stop) break;
            continue;
        }
        if (unknown || e.size > seg.end - pos - e.header) break;  // truncated before any audio
        if (e.id == kIdTracks) {
            const std::string problem =
                open_decoder(w, w.d.substr(pos + e.header, static_cast<size_t>(e.size)), dec, limit);
            if (!problem.empty()) return problem;
        }
        pos += e.header + static_cast<size_t>(e.size);
    }
    return {};
}

}  // namespace

AudioResult<std::vector<float>> decode_webm_pcm16k(std::string_view bytes, size_t max_output_samples) {
    Walk w{bytes, {}, {}, false};
    SegmentPos seg;
    std::string why;
    if (!find_segment(bytes, seg, why)) return fail(AudioErrorKind::InvalidInput, "audio_decode_failed", why);
    std::unique_ptr<Decoder> dec;
    const std::string problem = scan_segment(w, seg, dec, std::min(max_output_samples, kMaxDecodedSamples));
    if (!problem.empty()) return fail(AudioErrorKind::UnsupportedFormat, "unsupported_audio_format", problem);
    if (!dec) {
        if (w.track.other_audio) {
            return fail(AudioErrorKind::UnsupportedFormat, "unsupported_audio_format",
                        "Unsupported audio codec '" + w.track.other_codec +
                            "' in this WebM/MKV file. Tona reads Opus in WebM.");
        }
        return fail(AudioErrorKind::InvalidInput, "audio_decode_failed", "The WebM file has no audio track.");
    }
    if (!w.why.empty()) return fail(AudioErrorKind::UnsupportedFormat, "unsupported_audio_format", w.why + ".");
    if (dec->overflowed() || !dec->finish())
        return fail(AudioErrorKind::PayloadTooLarge, "audio_too_long",
                    "Decoded audio exceeds maximum supported duration");
    AudioResult<std::vector<float>> res;
    res.value = std::move(dec->output());
    if (res.value.empty())
        return fail(AudioErrorKind::InvalidInput, "audio_decode_failed", "The WebM file holds no decodable audio.");
    return res;
}

}  // namespace tona::audio
