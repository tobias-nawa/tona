// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "media/audio/aac_system.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>

#include "media/audio/aac_isolate.h"
#include "media/audio/container_decode.h"
#include "media/audio/mp4_demux.h"

#ifdef __linux__
#include <dlfcn.h>
#include <sys/stat.h>
#endif

namespace tona::audio {

namespace {

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
constexpr bool kSanitizerBuild = true;
#else
constexpr bool kSanitizerBuild = false;
#endif

constexpr int kModuleAacDec = 3;  // FDK_AACDEC in FDK_audio.h
constexpr size_t kMaxAccessUnit = 64U << 10;
constexpr int kMaxConsecutiveErrors = 16;
constexpr size_t kMaxAdtsFrames = 8U << 20;
constexpr int kTtMp4Raw = 0;  // TRANSPORT_TYPE TT_MP4_RAW
constexpr int kAacDecOk = 0;  // AAC_DECODER_ERROR
constexpr int kMaxChannels = 8;
constexpr int kMaxFrameSamples = 2048;  // per channel after SBR
constexpr int kLibInfoSlots = 32;       // FDK_MODULE_LAST

// FDK_audio.h LIB_INFO and aacdecoder_lib.h CStreamInfo (the three leading fields), as laid out by fdk-aac 2.0.x.
struct LibInfo {
    const char* title;
    const char* build_date;
    const char* build_time;
    int module_id;
    int version;
    unsigned flags;
    char version_str[32];
};
struct StreamInfo {
    int sample_rate;
    int frame_size;
    int num_channels;
};

using OpenFn = void* (*)(int, unsigned);
using CloseFn = void (*)(void*);
using ConfigRawFn = int (*)(void*, unsigned char**, const unsigned*);
using FillFn = int (*)(void*, unsigned char**, const unsigned*, unsigned*);
using DecodeFn = int (*)(void*, int16_t*, int, unsigned);
using InfoFn = StreamInfo* (*)(void*);
using LibInfoFn = int (*)(LibInfo*);

struct Api {
    OpenFn open = nullptr;
    CloseFn close = nullptr;
    ConfigRawFn config_raw = nullptr;
    FillFn fill = nullptr;
    DecodeFn decode = nullptr;
    InfoFn info = nullptr;
};

const char* const kLibName = "libfdk-aac.so.2";

std::vector<std::string> system_dirs() {
    return {"/usr/lib64", "/usr/lib/x86_64-linux-gnu", "/usr/lib/aarch64-linux-gnu", "/usr/lib",
            "/lib64",     "/lib/x86_64-linux-gnu",     "/lib/aarch64-linux-gnu",     "/lib"};
}

#ifdef __linux__

bool trusted(const std::string& path, bool dir, bool require_root) {
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) return false;
    if (dir ? !S_ISDIR(st.st_mode) : !S_ISREG(st.st_mode)) return false;
    if ((st.st_mode & (S_IWGRP | S_IWOTH)) != 0) return false;
    return !require_root || st.st_uid == 0;
}

template <class F>
bool bind(void* h, const char* name, F& out) {
    out = reinterpret_cast<F>(::dlsym(h, name));
    return out != nullptr;
}

bool load_api(void* h, Api& api, LibInfoFn& info_fn) {
    return bind(h, "aacDecoder_Open", api.open) && bind(h, "aacDecoder_Close", api.close) &&
           bind(h, "aacDecoder_ConfigRaw", api.config_raw) && bind(h, "aacDecoder_Fill", api.fill) &&
           bind(h, "aacDecoder_DecodeFrame", api.decode) && bind(h, "aacDecoder_GetStreamInfo", api.info) &&
           bind(h, "aacDecoder_GetLibInfo", info_fn);
}

// Opens the first trusted copy in `dirs` whose symbols and version fit. Never consults the environment or the
// working directory: every path is absolute and built from the fixed or caller-given folder list.
bool open_library(const AacLoadOptions& opts, Api& api) {
    const std::vector<std::string> dirs = opts.dirs.empty() ? system_dirs() : opts.dirs;
    for (const std::string& dir : dirs) {
        const std::string path = dir + "/" + kLibName;
        if (!trusted(dir, true, opts.require_root_owner) || !trusted(path, false, opts.require_root_owner)) continue;
        void* h = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
        if (h == nullptr) continue;
        Api candidate;
        LibInfoFn info_fn = nullptr;
        if (!load_api(h, candidate, info_fn)) continue;
        std::vector<LibInfo> infos(kLibInfoSlots);
        std::memset(infos.data(), 0, infos.size() * sizeof(LibInfo));
        if (info_fn(infos.data()) != 0) continue;
        for (const LibInfo& i : infos) {
            if (i.module_id != kModuleAacDec) continue;
            AacLibVersion v{i.module_id, i.version,
                            std::string(i.version_str, strnlen(i.version_str, sizeof(i.version_str)))};
            if (!aac_version_accepted(v)) continue;
            api = candidate;
            return true;
        }
    }
    return false;
}

#else

bool open_library(const AacLoadOptions&, Api&) { return false; }

#endif

// The default library is loaded once; a call with its own folders loads fresh (tests).
bool get_api(const AacLoadOptions& opts, Api& api) {
    if (!opts.dirs.empty()) return open_library(opts, api);
    static std::once_flag once;
    static Api cached;
    static bool ok = false;
    std::call_once(once, [] { ok = open_library({}, cached); });
    api = cached;
    return ok;
}

struct Decoder {
    const Api& api;
    void* h = nullptr;
    explicit Decoder(const Api& a) : api(a) { h = api.open(kTtMp4Raw, 1); }
    Decoder(const Decoder&) = delete;
    Decoder& operator=(const Decoder&) = delete;
    ~Decoder() {
        if (h != nullptr) api.close(h);
    }
};

AudioResult<std::vector<float>> fail(AudioError e) {
    AudioResult<std::vector<float>> r;
    r.error = std::move(e);
    return r;
}

AudioResult<std::vector<float>> damaged();

AudioError aac_isolation_error() {
    return {AudioErrorKind::UnsupportedFormat, "unsupported_audio_format",
            "AAC audio is not readable here: this system does not let Tona run the AAC decoder in an isolated process. "
            "Convert the file to WAV, MP3, FLAC, OGG, or WebM with Opus."};
}

AudioResult<std::vector<float>> damaged() {
    return fail({AudioErrorKind::InvalidInput, "audio_decode_failed",
                 "Could not read the AAC audio: it is damaged or uses a profile the system decoder does not support."});
}

// Receives decoded 16-bit frames; returns false to stop.
using FrameSink = std::function<bool(const int16_t*, int frames, int channels, int rate)>;

enum class LoopResult { Ok, Damaged, Stopped };

bool stream_info_fits(const StreamInfo* info) {
    return info != nullptr && info->num_channels >= 1 && info->num_channels <= kMaxChannels && info->frame_size >= 1 &&
           info->frame_size <= kMaxFrameSamples && info->sample_rate >= kMinSampleRate &&
           info->sample_rate <= kMaxSampleRate;
}

// One access unit through the library. Returns false when the unit could not be decoded.
bool decode_unit(const Api& api, void* h, std::string_view au, std::vector<int16_t>& pcm) {
    auto* buf = reinterpret_cast<unsigned char*>(const_cast<char*>(au.data()));
    const auto size = static_cast<unsigned>(au.size());
    unsigned valid = size;
    return api.fill(h, &buf, &size, &valid) == kAacDecOk &&
           api.decode(h, pcm.data(), static_cast<int>(pcm.size()), 0) == kAacDecOk;
}

LoopResult run_decoder(const Api& api, const std::vector<std::string_view>& units, const std::string& asc,
                       const FrameSink& emit) {
    Decoder dec(api);
    if (dec.h == nullptr || asc.empty()) return LoopResult::Damaged;
    auto conf = reinterpret_cast<unsigned char*>(const_cast<char*>(asc.data()));
    const auto conf_len = static_cast<unsigned>(asc.size());
    if (api.config_raw(dec.h, &conf, &conf_len) != kAacDecOk) return LoopResult::Damaged;
    std::vector<int16_t> pcm(static_cast<size_t>(kMaxChannels) * kMaxFrameSamples);
    int errors = 0;
    for (const std::string_view au : units) {
        if (au.empty() || au.size() > kMaxAccessUnit) continue;
        if (!decode_unit(api, dec.h, au, pcm)) {
            if (++errors > kMaxConsecutiveErrors) return LoopResult::Damaged;
            continue;
        }
        errors = 0;
        const StreamInfo* info = api.info(dec.h);
        if (!stream_info_fits(info)) return LoopResult::Damaged;
        if (!emit(pcm.data(), info->frame_size, info->num_channels, info->sample_rate)) return LoopResult::Stopped;
    }
    return LoopResult::Ok;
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
    AudioResult<std::vector<float>> finish(LoopResult r) {
        AudioResult<std::vector<float>> res;
        if (too_long_ || (sink_ && !sink_->finish())) return fail(audio_too_long_error());
        if (r != LoopResult::Ok || !sink_) return damaged();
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

AudioResult<std::vector<float>> decode_units(const std::vector<std::string_view>& units, const std::string& asc,
                                             size_t max_out, const AacLoadOptions& opts) {
    Api api;
    if (asc.empty()) return damaged();
    if (!get_api(opts, api)) return fail(aac_unsupported_error());
    Collector col(std::min(max_out, kMaxDecodedSamples));
    LoopResult r = LoopResult::Damaged;
    // Sanitizer builds map huge address ranges that the child's limits and filter would refuse; they decode in process.
    if (opts.isolate && !kSanitizerBuild) {
        using isolate::Outcome;
        const auto out = isolate::run(
            [&](const isolate::Emit& emit) { return run_decoder(api, units, asc, emit) == LoopResult::Ok ? 0 : 1; },
            [&](const int16_t* p, int f, int c, int rate) { return col.add(p, f, c, rate); });
        if (out == Outcome::Unavailable) return fail(aac_isolation_error());
        r = out == Outcome::Ok ? LoopResult::Ok : (out == Outcome::Stopped ? LoopResult::Stopped : LoopResult::Damaged);
    } else {
        r = run_decoder(api, units, asc,
                        [&](const int16_t* p, int f, int c, int rate) { return col.add(p, f, c, rate); });
    }
    return col.finish(r);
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

bool aac_version_accepted(const AacLibVersion& v) {
    if (v.module_id != kModuleAacDec) return false;
    const int major = (v.version >> 24) & 0xFF;
    const int minor = (v.version >> 16) & 0xFF;
    const int patch = (v.version >> 8) & 0xFF;
    char want[32];
    std::snprintf(want, sizeof(want), "%d.%d.%d", major, minor, patch);
    // The version string proves the struct layout was read correctly; both must agree.
    return v.version_str == want && major == 3 && minor <= 2;
}

bool aac_system_available(const AacLoadOptions& opts) {
    Api api;
    return get_api(opts, api);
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
