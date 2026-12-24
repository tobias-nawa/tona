// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "media/audio/aac_system.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>

#include "media/audio/aac_helper.h"
#include "media/audio/aac_isolate.h"
#include "media/audio/aac_lib.h"
#include "media/audio/aac_proto.h"
#include "media/audio/container_decode.h"
#include "media/audio/mp4_demux.h"

namespace tona::audio {

namespace {

constexpr size_t kMaxAdtsFrames = 8U << 20;

AudioResult<std::vector<float>> fail(AudioError e) {
    AudioResult<std::vector<float>> r;
    r.error = std::move(e);
    return r;
}

AudioError aac_isolation_error() {
    return {AudioErrorKind::UnsupportedFormat, "unsupported_audio_format",
            "AAC audio is not readable here: this system does not let Tona run the AAC decoder in an isolated process. "
            "Convert the file to WAV, MP3, FLAC, OGG, or WebM with Opus."};
}

AudioResult<std::vector<float>> damaged() {
    return fail({AudioErrorKind::InvalidInput, "audio_decode_failed",
                 "Could not read the AAC audio: it is damaged or uses a profile the system decoder does not support."});
}

class Collector {
public:
    explicit Collector(size_t limit) : limit_(limit) {}
    bool add(const int16_t* pcm, int frames, int channels, int rate) {
        if (rate_ != 0 && rate != rate_) return false;
        if (!sink_) {
            rate_ = rate;
            sink_ = std::make_unique<PcmSink>(rate, limit_);
        }
        const size_t n = static_cast<size_t>(frames) * static_cast<size_t>(channels);
        fl_.resize(n);
        for (size_t i = 0; i < n; i++) fl_[i] = static_cast<float>(pcm[i]) / 32768.0f;
        if (sink_->push(fl_.data(), static_cast<size_t>(frames), channels)) return true;
        too_long_ = true;
        return false;
    }
    AudioResult<std::vector<float>> finish(aac::Loop r) {
        AudioResult<std::vector<float>> res;
        if (too_long_ || (sink_ && !sink_->finish())) return fail(audio_too_long_error());
        if (r != aac::Loop::Ok || !sink_) return damaged();
        res.value = std::move(sink_->output());
        if (res.value.empty()) return damaged();
        return res;
    }

private:
    size_t limit_;
    int rate_ = 0;
    bool too_long_ = false;
    std::unique_ptr<PcmSink> sink_;
    std::vector<float> fl_;
};

std::vector<std::string> helper_args(const AacLoadOptions& opts, bool probe) {
    std::vector<std::string> args{aac::kHelperArg};
    if (probe) args.emplace_back("--probe");
    for (const std::string& d : opts.dirs) {
        args.emplace_back("--lib-dir");
        args.push_back(d);
    }
    if (!opts.require_root_owner) args.emplace_back("--any-owner");
    return args;
}

std::string helper_path(const AacLoadOptions& opts) {
    return opts.helper.empty() ? isolate::default_helper() : opts.helper;
}

AudioResult<std::vector<float>> decode_in_helper(const std::vector<std::string_view>& units, const std::string& asc,
                                                 Collector& col, const AacLoadOptions& opts) {
    size_t next = 0;
    isolate::Job job;
    job.helper = helper_path(opts);
    job.args = helper_args(opts, false);
    job.asc = asc;
    job.next_unit = [&](std::string& unit) {
        if (next >= units.size()) return false;
        unit.assign(units[next++]);
        return true;
    };
    size_t input_bytes = asc.size();
    for (const std::string_view u : units) input_bytes += u.size();
    const auto out = isolate::run(
        job, [&](const int16_t* p, int f, int c, int rate) { return col.add(p, f, c, rate); },
        isolate::limits_for(input_bytes));
    switch (out) {
        case isolate::Outcome::LibraryMissing:
            return fail(aac_unsupported_error());
        case isolate::Outcome::Unavailable:
            return fail(aac_isolation_error());
        case isolate::Outcome::Ok:
            return col.finish(aac::Loop::Ok);
        case isolate::Outcome::Stopped:
            return col.finish(aac::Loop::Stopped);
        case isolate::Outcome::Damaged:
            break;
    }
    return col.finish(aac::Loop::Damaged);
}

// In-process route: tests that run under sanitizers, and nothing else.
AudioResult<std::vector<float>> decode_in_process(const std::vector<std::string_view>& units, const std::string& asc,
                                                  Collector& col, const AacLoadOptions& opts) {
    aac::Api api;
    if (!aac::open_library(opts.dirs, opts.require_root_owner, api)) return fail(aac_unsupported_error());
    size_t next = 0;
    const aac::Loop r = aac::run_decoder(
        api, asc,
        [&](std::string& unit) {
            if (next >= units.size()) return false;
            unit.assign(units[next++]);
            return true;
        },
        [&](const int16_t* p, int f, int c, int rate) { return col.add(p, f, c, rate); });
    return col.finish(r);
}

AudioResult<std::vector<float>> decode_units(const std::vector<std::string_view>& units, const std::string& asc,
                                             size_t max_out, const AacLoadOptions& opts) {
    if (asc.empty()) return damaged();
    Collector col(std::min(max_out, kMaxDecodedSamples));
    return opts.isolate ? decode_in_helper(units, asc, col, opts) : decode_in_process(units, asc, col, opts);
}

// Variable-length descriptor size: 1 to 4 bytes of 7 bits, high bit set while more follow.
bool desc_size(std::string_view d, size_t& pos, size_t& size) {
    size = 0;
    for (int i = 0; i < 4; i++) {
        if (pos >= d.size()) return false;
        const auto b = static_cast<uint8_t>(d[pos++]);
        size = (size << 7) | (b & 0x7FU);
        if ((b & 0x80U) == 0) return true;
    }
    return false;
}

}  // namespace

bool aac_system_available(const AacLoadOptions& opts) {
    if (!opts.isolate) {
        aac::Api api;
        return aac::open_library(opts.dirs, opts.require_root_owner, api);
    }
    isolate::Job job;
    job.helper = helper_path(opts);
    job.args = helper_args(opts, true);
    job.asc = std::string("\x12\x10", 2);
    job.next_unit = [](std::string&) { return false; };
    const auto out = isolate::run(job, [](const int16_t*, int, int, int) { return true; }, isolate::limits_for(0));
    return out == isolate::Outcome::Ok;  // anything else, including a helper that died, is not available
}

std::string asc_from_adts(const unsigned char* h) {
    if (h[0] != 0xFF || (h[1] & 0xF6U) != 0xF0U) return {};
    const unsigned profile = (h[2] >> 6) & 3U;
    const unsigned sfi = (h[2] >> 2) & 15U;
    const unsigned ch = ((h[2] & 1U) << 2) | (h[3] >> 6);
    if (sfi > 12 || ch == 0 || ch > 7) return {};
    const unsigned aot = profile + 1;
    const unsigned v = (aot << 11) | (sfi << 7) | (ch << 3);
    return {static_cast<char>(v >> 8), static_cast<char>(v & 0xFF)};
}

namespace {

// The body of the first descriptor with tag `want` in `d` (1-byte tag, 1 to 4 byte size).
bool find_descriptor(std::string_view d, uint8_t want, std::string_view& body) {
    size_t pos = 0;
    while (pos < d.size()) {
        const auto tag = static_cast<uint8_t>(d[pos++]);
        size_t len = 0;
        if (!desc_size(d, pos, len) || len > d.size() - pos) return false;
        if (tag == want) {
            body = d.substr(pos, len);
            return true;
        }
        pos += len;
    }
    return false;
}

// Bytes of the ES descriptor before its nested descriptors: ES_ID, flags, then the optional dependency, URL, and OCR.
size_t es_descriptor_prefix(std::string_view es) {
    if (es.size() < 3) return es.size() + 1;
    const auto flags = static_cast<uint8_t>(es[2]);
    size_t skip = 3 + ((flags & 0x80U) != 0 ? 2 : 0) + ((flags & 0x20U) != 0 ? 2 : 0);
    if ((flags & 0x40U) != 0 && skip < es.size()) skip += 1 + static_cast<uint8_t>(es[skip]);
    return skip;
}

}  // namespace

std::string asc_from_esds(std::string_view esds) {
    std::string_view es;
    std::string_view config;
    std::string_view asc;
    if (esds.size() < 4 || !find_descriptor(esds.substr(4), 0x03, es)) return {};
    const size_t prefix = es_descriptor_prefix(es);
    if (prefix > es.size() || !find_descriptor(es.substr(prefix), 0x04, config)) return {};
    // DecoderConfigDescr: object type, stream type, buffer size, max and average bit rate, then the specific info.
    constexpr size_t kConfigFixed = 13;
    if (config.size() < kConfigFixed + 2) return {};
    const auto oti = static_cast<uint8_t>(config[0]);
    const bool aac = oti == 0x40 || (oti >= 0x66 && oti <= 0x68);
    if (!aac || !find_descriptor(config.substr(kConfigFixed), 0x05, asc)) return {};
    return asc.size() >= 2 && asc.size() <= 64 ? std::string(asc) : std::string();
}

AudioResult<std::vector<float>> decode_aac_mp4(std::string_view bytes, size_t max_output_samples,
                                               const AacLoadOptions& opts) {
    Mp4AudioTrack track;
    std::string why;
    if (!parse_mp4_audio(bytes, track, why) || track.codec != "mp4a") return damaged();
    std::vector<std::string_view> units;
    units.reserve(track.samples.size());
    for (const Mp4Sample& s : track.samples) units.push_back(bytes.substr(s.offset, s.size));
    return decode_units(units, asc_from_esds(track.codec_config), max_output_samples, opts);
}

AudioResult<std::vector<float>> decode_aac_adts(std::string_view bytes, size_t max_output_samples,
                                                const AacLoadOptions& opts) {
    std::vector<std::string_view> units;
    std::string asc;
    size_t pos = 0;
    while (pos + 7 <= bytes.size() && units.size() < kMaxAdtsFrames) {
        const auto* h = reinterpret_cast<const unsigned char*>(bytes.data()) + pos;
        if (h[0] != 0xFF || (h[1] & 0xF6U) != 0xF0U) {
            pos++;  // resynchronize after garbage or a tag
            continue;
        }
        const size_t len = (static_cast<size_t>(h[3] & 3U) << 11) | (static_cast<size_t>(h[4]) << 3) | (h[5] >> 5);
        const size_t hdr = (h[1] & 1U) != 0 ? 7 : 9;
        if (len < hdr || len > bytes.size() - pos) break;
        if (asc.empty()) asc = asc_from_adts(h);
        units.push_back(bytes.substr(pos + hdr, len - hdr));
        pos += len;
    }
    return decode_units(units, asc, max_output_samples, opts);
}

}  // namespace tona::audio
