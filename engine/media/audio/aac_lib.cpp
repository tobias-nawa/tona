// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "media/audio/aac_lib.h"

#include <cstdio>
#include <cstring>

#include "media/audio/aac_system.h"
#include "media/audio/wav.h"

#ifdef __linux__
#include <dlfcn.h>
#include <sys/stat.h>
#endif

namespace tona::audio::aac {

namespace {

constexpr int kModuleAacDec = 3;  // FDK_AACDEC in FDK_audio.h
constexpr size_t kMaxAccessUnit = 64U << 10;
constexpr int kMaxConsecutiveErrors = 16;
constexpr int kTtMp4Raw = 0;  // TRANSPORT_TYPE TT_MP4_RAW
constexpr int kAacDecOk = 0;  // AAC_DECODER_ERROR
constexpr int kMaxChannels = 8;
constexpr int kMaxFrameSamples = 2048;  // per channel after SBR
#ifdef __linux__

constexpr int kLibInfoSlots = 32;  // FDK_MODULE_LAST
const char* const kLibName = "libfdk-aac.so.2";

// FDK_audio.h LIB_INFO as laid out by fdk-aac 2.0.x; the version string must agree with the number (checked below).
struct LibInfo {
    const char* title;
    const char* build_date;
    const char* build_time;
    int module_id;
    int version;
    unsigned flags;
    char version_str[32];
};
using LibInfoFn = int (*)(LibInfo*);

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
           bind(h, "aacDecoder_GetLibInfo", info_fn) && (bind(h, "aacDecoder_SetParam", api.set_param), true);
}

bool version_fits(LibInfoFn info_fn) {
    std::vector<LibInfo> infos(kLibInfoSlots);
    std::memset(infos.data(), 0, infos.size() * sizeof(LibInfo));
    if (info_fn(infos.data()) != 0) return false;
    for (const LibInfo& i : infos) {
        if (i.module_id != kModuleAacDec) continue;
        const AacLibVersion v{i.module_id, i.version,
                              std::string(i.version_str, strnlen(i.version_str, sizeof(i.version_str)))};
        if (aac_version_accepted(v)) return true;
    }
    return false;
}

#endif

// AACDEC_PARAM of aacdecoder_lib.h (fdk-aac 2.0.x). The defaults differ between builds of the library: the limiter adds
// up to 15 ms of delay and the DRC reference level normalizes the loudness. Turned off, the same file gives the same
// samples on every distribution (measured: Debian 13 delayed the start by 240 samples at 16 kHz with the limiter on).
constexpr int kParamLimiterEnable = 0x0004;
constexpr int kParamDrcReferenceLevel = 0x0202;  // any value below 0 switches loudness normalization and DRC off
constexpr int kParamUniDrcSetEffect = 0x0206;    // -1: MPEG-D DRC off

void use_plain_output(const Api& api, void* h) {
    if (api.set_param == nullptr) return;
    api.set_param(h, kParamLimiterEnable, 0);
    api.set_param(h, kParamDrcReferenceLevel, -1);
    api.set_param(h, kParamUniDrcSetEffect, -1);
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

bool stream_info_fits(const Api::StreamInfo* info) {
    return info != nullptr && info->num_channels >= 1 && info->num_channels <= kMaxChannels && info->frame_size >= 1 &&
           info->frame_size <= kMaxFrameSamples && info->sample_rate >= kMinSampleRate &&
           info->sample_rate <= kMaxSampleRate;
}

// One access unit through the library. Returns false when the unit could not be decoded.
bool decode_unit(const Api& api, void* h, std::string& au, std::vector<int16_t>& pcm) {
    auto* buf = reinterpret_cast<unsigned char*>(au.data());
    const auto size = static_cast<unsigned>(au.size());
    unsigned valid = size;
    return api.fill(h, &buf, &size, &valid) == kAacDecOk &&
           api.decode(h, pcm.data(), static_cast<int>(pcm.size()), 0) == kAacDecOk;
}

}  // namespace

std::vector<std::string> system_dirs() {
    return {"/usr/lib64", "/usr/lib/x86_64-linux-gnu", "/usr/lib/aarch64-linux-gnu", "/usr/lib",
            "/lib64",     "/lib/x86_64-linux-gnu",     "/lib/aarch64-linux-gnu",     "/lib"};
}

#ifdef __linux__
bool open_library(const std::vector<std::string>& dirs_in, bool require_root, Api& api) {
    const std::vector<std::string> dirs = dirs_in.empty() ? system_dirs() : dirs_in;
    for (const std::string& dir : dirs) {
        const std::string path = dir + "/" + kLibName;
        if (!trusted(dir, true, require_root) || !trusted(path, false, require_root)) continue;
        void* h = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (h == nullptr) continue;
        Api candidate;
        LibInfoFn info_fn = nullptr;
        if (!load_api(h, candidate, info_fn) || !version_fits(info_fn)) {
            ::dlclose(h);
            continue;
        }
        api = candidate;
        return true;
    }
    return false;
}
#else
bool open_library(const std::vector<std::string>&, bool, Api&) { return false; }
#endif

Loop run_decoder(const Api& api, std::string_view asc, const UnitSource& next, const FrameSink& emit) {
    Decoder dec(api);
    if (dec.h == nullptr || asc.empty()) return Loop::Damaged;
    use_plain_output(api, dec.h);
    std::string conf(asc);
    auto* conf_ptr = reinterpret_cast<unsigned char*>(conf.data());
    const auto conf_len = static_cast<unsigned>(conf.size());
    if (api.config_raw(dec.h, &conf_ptr, &conf_len) != kAacDecOk) return Loop::Damaged;
    std::vector<int16_t> pcm(static_cast<size_t>(kMaxChannels) * kMaxFrameSamples);
    int errors = 0;
    std::string au;
    while (next(au)) {
        if (au.empty() || au.size() > kMaxAccessUnit) continue;
        if (!decode_unit(api, dec.h, au, pcm)) {
            if (++errors > kMaxConsecutiveErrors) return Loop::Damaged;
            continue;
        }
        errors = 0;
        const Api::StreamInfo* info = api.info(dec.h);
        if (!stream_info_fits(info)) return Loop::Damaged;
        if (!emit(pcm.data(), info->frame_size, info->num_channels, info->sample_rate)) return Loop::Stopped;
    }
    return Loop::Ok;
}

}  // namespace tona::audio::aac

namespace tona::audio {

bool aac_version_accepted(const AacLibVersion& v) {
    if (v.module_id != aac::kModuleAacDec) return false;
    const int major = (v.version >> 24) & 0xFF;
    const int minor = (v.version >> 16) & 0xFF;
    const int patch = (v.version >> 8) & 0xFF;
    char want[32];
    std::snprintf(want, sizeof(want), "%d.%d.%d", major, minor, patch);
    // The version string proves the struct layout was read correctly; both must agree.
    return v.version_str == want && major == 3 && minor <= 2;
}

}  // namespace tona::audio
