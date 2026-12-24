// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "media/audio/aac_mf.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <mfapi.h>
#include <mferror.h>
#include <mftransform.h>
#include <windows.h>
#endif

#include "media/audio/aac_proto.h"
#include "media/audio/wav.h"

namespace tona::audio::aac {

namespace {

constexpr std::array<int, 13> kRates = {96000, 88200, 64000, 48000, 44100, 32000, 24000,
                                        22050, 16000, 12000, 11025, 8000,  7350};
constexpr int kMaxMftChannels = 6;  // the decoder transform's limit (Microsoft Learn: AAC Decoder, Format Constraints)

// Reads `n` bits (n <= 24) from `v` at bit position `pos`.
bool take_bits(std::string_view v, size_t& pos, int n, unsigned& out) {
    if (pos + static_cast<size_t>(n) > v.size() * 8) return false;
    out = 0;
    for (int i = 0; i < n; i++, pos++) {
        out = (out << 1) | ((static_cast<unsigned char>(v[pos / 8]) >> (7 - pos % 8)) & 1U);
    }
    return true;
}

}  // namespace

bool parse_asc(std::string_view asc, AscFormat& out) {
    size_t pos = 0;
    unsigned aot = 0;
    unsigned sfi = 0;
    unsigned ch = 0;
    unsigned rate = 0;
    if (!take_bits(asc, pos, 5, aot)) return false;
    if (aot == 31) {  // escape: the object type continues in 6 more bits
        unsigned ext = 0;
        if (!take_bits(asc, pos, 6, ext)) return false;  // the extended type itself is not needed, only its bits
    }
    if (!take_bits(asc, pos, 4, sfi)) return false;
    if (sfi == 15) {
        if (!take_bits(asc, pos, 24, rate)) return false;
    } else if (sfi < kRates.size()) {
        rate = static_cast<unsigned>(kRates[sfi]);
    } else {
        return false;
    }
    if (!take_bits(asc, pos, 4, ch) || ch == 0 || ch > static_cast<unsigned>(kMaxMftChannels)) return false;
    if (rate < static_cast<unsigned>(kMinSampleRate) || rate > static_cast<unsigned>(kMaxSampleRate)) return false;
    out.channels = static_cast<int>(ch);
    out.rate = static_cast<int>(rate);
    return true;
}

#ifndef _WIN32

bool mf_aac_available() { return false; }
Loop run_mf_decoder(std::string_view, const UnitSource&, const FrameSink&) { return Loop::Damaged; }

#else

namespace {

// CLSID_CMSAACDecMFT (wmcodecdsp.h; Microsoft Learn, "AAC Decoder"), written out so no extra import library is needed.
constexpr GUID kClsidAacDecMft = {0x32D186A7, 0x218F, 0x4C75, {0x88, 0x76, 0xDD, 0x77, 0x27, 0x3A, 0x89, 0x99}};
// Errors in a row that end a stream, as in the Linux decoder loop (aac_lib.cpp).
constexpr int kMaxConsecutiveErrors = 16;
// One input access unit gives 1024 frames per channel, 2048 with SBR; a transform that returns more per call is not
// believed (the server rejects records above kMaxRecordFrames anyway).
constexpr size_t kMaxOutputBytes = static_cast<size_t>(kMaxRecordFrames) * kMaxMftChannels * sizeof(int16_t);

template <class T>
struct Com {
    T* p = nullptr;
    Com() = default;
    Com(const Com&) = delete;
    Com& operator=(const Com&) = delete;
    ~Com() {
        if (p != nullptr) p->Release();
    }
    T** put() {
        if (p != nullptr) p->Release();
        p = nullptr;
        return &p;
    }
    T* operator->() const { return p; }
};

struct MfApi {
    using StartupFn = HRESULT(STDAPICALLTYPE*)(ULONG, DWORD);
    using ShutdownFn = HRESULT(STDAPICALLTYPE*)();
    using TypeFn = HRESULT(STDAPICALLTYPE*)(IMFMediaType**);
    using SampleFn = HRESULT(STDAPICALLTYPE*)(IMFSample**);
    using BufferFn = HRESULT(STDAPICALLTYPE*)(DWORD, IMFMediaBuffer**);
    HMODULE lib = nullptr;
    ShutdownFn shutdown = nullptr;
    TypeFn media_type = nullptr;
    SampleFn sample = nullptr;
    BufferFn buffer = nullptr;
    bool started = false;
    MfApi() = default;
    MfApi(const MfApi&) = delete;
    MfApi& operator=(const MfApi&) = delete;
    ~MfApi() {
        if (started && shutdown != nullptr) shutdown();
        if (lib != nullptr) FreeLibrary(lib);
    }
    // The system folder only: no hard import (Windows N editions) and no search of the current directory.
    bool load() {
        lib = LoadLibraryExW(L"mfplat.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (lib == nullptr) return false;
        const auto startup = reinterpret_cast<StartupFn>(GetProcAddress(lib, "MFStartup"));
        shutdown = reinterpret_cast<ShutdownFn>(GetProcAddress(lib, "MFShutdown"));
        media_type = reinterpret_cast<TypeFn>(GetProcAddress(lib, "MFCreateMediaType"));
        sample = reinterpret_cast<SampleFn>(GetProcAddress(lib, "MFCreateSample"));
        buffer = reinterpret_cast<BufferFn>(GetProcAddress(lib, "MFCreateMemoryBuffer"));
        if (!startup || !shutdown || !media_type || !sample || !buffer) return false;
        started = SUCCEEDED(startup(MF_VERSION, MFSTARTUP_LITE));
        return started;
    }
};

struct ComScope {
    bool ok = false;
    bool owned = false;
    ComScope() {
        const HRESULT hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        owned = hr == S_OK || hr == S_FALSE;
        ok = owned || hr == RPC_E_CHANGED_MODE;
    }
    ComScope(const ComScope&) = delete;
    ComScope& operator=(const ComScope&) = delete;
    ~ComScope() {
        if (owned) CoUninitialize();
    }
};

// MF_MT_USER_DATA for raw AAC: the HEAACWAVEINFO members after WAVEFORMATEX (payload type 0 = raw, profile level 0,
// struct type 0, two reserved fields: 12 bytes), then the AudioSpecificConfig (Microsoft Learn: AAC Decoder, Input
// Types).
std::vector<uint8_t> user_data(std::string_view asc) {
    constexpr size_t kHeaacInfoBytes = 12;
    std::vector<uint8_t> v(kHeaacInfoBytes, 0);
    v.insert(v.end(), asc.begin(), asc.end());
    return v;
}

bool set_input_type(IMFTransform* t, const MfApi& mf, std::string_view asc, const AscFormat& fmt) {
    Com<IMFMediaType> type;
    if (FAILED(mf.media_type(type.put()))) return false;
    const std::vector<uint8_t> ud = user_data(asc);
    return SUCCEEDED(type->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Audio)) &&
           SUCCEEDED(type->SetGUID(MF_MT_SUBTYPE, MFAudioFormat_AAC)) &&
           SUCCEEDED(type->SetUINT32(MF_MT_AAC_PAYLOAD_TYPE, 0)) &&
           SUCCEEDED(type->SetUINT32(MF_MT_AUDIO_NUM_CHANNELS, static_cast<UINT32>(fmt.channels))) &&
           SUCCEEDED(type->SetUINT32(MF_MT_AUDIO_SAMPLES_PER_SECOND, static_cast<UINT32>(fmt.rate))) &&
           SUCCEEDED(type->SetBlob(MF_MT_USER_DATA, ud.data(), static_cast<UINT32>(ud.size()))) &&
           SUCCEEDED(t->SetInputType(0, type.p, 0));
}

// Picks the 16-bit PCM output type the transform offers.
bool pick_output_type(IMFTransform* t) {
    for (DWORD i = 0;; i++) {
        Com<IMFMediaType> type;
        if (FAILED(t->GetOutputAvailableType(0, i, type.put()))) return false;
        GUID sub{};
        UINT32 bits = 0;
        if (FAILED(type->GetGUID(MF_MT_SUBTYPE, &sub)) || sub != MFAudioFormat_PCM) continue;
        if (FAILED(type->GetUINT32(MF_MT_AUDIO_BITS_PER_SAMPLE, &bits)) || bits != 16) continue;
        return SUCCEEDED(t->SetOutputType(0, type.p, 0));
    }
}

struct Transform {
    Com<IMFTransform> t;
    int channels = 0;
    int rate = 0;
    size_t out_bytes = kMaxOutputBytes;  // what the transform needs for one output sample (it answers with "incomplete"
                                         // and no data into a smaller buffer)
    bool open(const MfApi& mf, std::string_view asc, const AscFormat& fmt) {
        if (FAILED(CoCreateInstance(kClsidAacDecMft, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(t.put())))) {
            return false;
        }
        return set_input_type(t.p, mf, asc, fmt) && pick_output_type(t.p) && read_format() && read_output_size() &&
               SUCCEEDED(t->ProcessMessage(MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, 0)) &&
               SUCCEEDED(t->ProcessMessage(MFT_MESSAGE_NOTIFY_START_OF_STREAM, 0));
    }
    bool read_output_size() {
        MFT_OUTPUT_STREAM_INFO info{};
        if (FAILED(t->GetOutputStreamInfo(0, &info))) return false;
        constexpr size_t kBelieved = 16 * kMaxOutputBytes;  // a size beyond this is not a decoder's answer
        if (info.cbSize > kBelieved) return false;
        out_bytes = std::max<size_t>(kMaxOutputBytes, info.cbSize);
        return true;
    }
    bool read_format() {
        Com<IMFMediaType> type;
        UINT32 ch = 0;
        UINT32 hz = 0;
        if (FAILED(t->GetOutputCurrentType(0, type.put())) || FAILED(type->GetUINT32(MF_MT_AUDIO_NUM_CHANNELS, &ch)) ||
            FAILED(type->GetUINT32(MF_MT_AUDIO_SAMPLES_PER_SECOND, &hz))) {
            return false;
        }
        channels = static_cast<int>(ch);
        rate = static_cast<int>(hz);
        return channels >= 1 && channels <= kMaxMftChannels && rate >= kMinSampleRate && rate <= kMaxSampleRate;
    }
};

bool give_unit(const MfApi& mf, IMFTransform* t, const std::string& unit) {
    Com<IMFMediaBuffer> buf;
    Com<IMFSample> sample;
    BYTE* dst = nullptr;
    if (FAILED(mf.buffer(static_cast<DWORD>(unit.size()), buf.put())) || FAILED(buf->Lock(&dst, nullptr, nullptr))) {
        return false;
    }
    std::memcpy(dst, unit.data(), unit.size());
    buf->Unlock();
    return SUCCEEDED(buf->SetCurrentLength(static_cast<DWORD>(unit.size()))) && SUCCEEDED(mf.sample(sample.put())) &&
           SUCCEEDED(sample->AddBuffer(buf.p)) && SUCCEEDED(t->ProcessInput(0, sample.p, 0));
}

enum class Pull { More, NeedInput, Failed, Stopped };

// Hands `frames` interleaved frames to the sink in records of at most kMaxRecordFrames; false when it asks to stop.
bool emit_records(const Transform& tr, const BYTE* src, size_t frames, const FrameSink& emit) {
    const size_t frame_bytes = static_cast<size_t>(tr.channels) * sizeof(int16_t);
    for (size_t at = 0; at < frames; at += kMaxRecordFrames) {
        const int n = static_cast<int>(std::min<size_t>(kMaxRecordFrames, frames - at));
        std::vector<int16_t> pcm(static_cast<size_t>(n) * tr.channels);
        std::memcpy(pcm.data(), src + at * frame_bytes, pcm.size() * sizeof(int16_t));
        if (!emit(pcm.data(), n, tr.channels, tr.rate)) return false;
    }
    return true;
}

// A sample with an empty buffer of `bytes` for the transform to write into.
bool make_output_sample(const MfApi& mf, size_t bytes, Com<IMFMediaBuffer>& buf, Com<IMFSample>& sample) {
    return SUCCEEDED(mf.buffer(static_cast<DWORD>(bytes), buf.put())) && SUCCEEDED(mf.sample(sample.put())) &&
           SUCCEEDED(sample->AddBuffer(buf.p));
}

// Takes decoded blocks out of the transform until it wants input. Blocks are cut to the protocol's record size.
Pull pull_output(const MfApi& mf, Transform& tr, const FrameSink& emit) {
    int idle = 0;  // answers that carry no audio in a row: a transform that only reports changes ends the call
    for (;;) {
        if (++idle > kMaxConsecutiveErrors) return Pull::Failed;
        Com<IMFMediaBuffer> buf;
        Com<IMFSample> sample;
        if (!make_output_sample(mf, tr.out_bytes, buf, sample)) return Pull::Failed;
        MFT_OUTPUT_DATA_BUFFER out{};
        out.pSample = sample.p;
        DWORD status = 0;
        const HRESULT hr = tr.t->ProcessOutput(0, 1, &out, &status);
        if (out.pEvents != nullptr) out.pEvents->Release();
        if (hr == MF_E_TRANSFORM_NEED_MORE_INPUT) return Pull::NeedInput;
        if (hr == MF_E_TRANSFORM_STREAM_CHANGE) {
            if (!pick_output_type(tr.t.p) || !tr.read_format() || !tr.read_output_size()) return Pull::Failed;
            continue;
        }
        if (FAILED(hr)) return Pull::Failed;
        BYTE* src = nullptr;
        DWORD len = 0;
        if (FAILED(buf->Lock(&src, nullptr, &len))) return Pull::Failed;
        const size_t frame_bytes = static_cast<size_t>(tr.channels) * sizeof(int16_t);
        const size_t frames = len / frame_bytes;
        if (frames > 0) idle = 0;
        const bool go = emit_records(tr, src, frames, emit);
        buf->Unlock();
        if (!go) return Pull::Stopped;
    }
}

Loop decode_all(const MfApi& mf, Transform& tr, const UnitSource& next, const FrameSink& emit) {
    int errors = 0;
    std::string unit;
    while (next(unit)) {
        if (unit.empty() || unit.size() > kMaxUnitBytes) continue;
        if (!give_unit(mf, tr.t.p, unit)) {
            if (++errors > kMaxConsecutiveErrors) return Loop::Damaged;
            continue;
        }
        const Pull p = pull_output(mf, tr, emit);
        if (p == Pull::Stopped) return Loop::Stopped;
        if (p == Pull::Failed) {
            if (++errors > kMaxConsecutiveErrors) return Loop::Damaged;
            continue;
        }
        errors = 0;
    }
    tr.t->ProcessMessage(MFT_MESSAGE_COMMAND_DRAIN, 0);
    const Pull last = pull_output(mf, tr, emit);
    return last == Pull::Stopped ? Loop::Stopped : Loop::Ok;
}

}  // namespace

bool mf_aac_available() {
    ComScope com;
    MfApi mf;
    if (!com.ok || !mf.load()) return false;
    Com<IMFTransform> t;
    return SUCCEEDED(CoCreateInstance(kClsidAacDecMft, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(t.put())));
}

Loop run_mf_decoder(std::string_view asc, const UnitSource& next, const FrameSink& emit) {
    AscFormat fmt;
    if (!parse_asc(asc, fmt)) return Loop::Damaged;
    ComScope com;
    MfApi mf;
    if (!com.ok || !mf.load()) return Loop::Damaged;
    Transform tr;
    if (!tr.open(mf, asc, fmt)) return Loop::Damaged;
    return decode_all(mf, tr, next, emit);
}

#endif

}  // namespace tona::audio::aac
