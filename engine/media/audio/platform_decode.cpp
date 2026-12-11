// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Native OS in-memory audio decoders for M4A/AAC/MP4/AIFF/CAF (macOS AudioToolbox, Windows Media Foundation).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "media/audio/native_decode.h"

#if defined(__APPLE__)
#include <AudioToolbox/AudioToolbox.h>
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <mfapi.h>
#include <mferror.h>
#include <mfidl.h>
#include <mfreadwrite.h>
#include <objbase.h>
#include <windows.h>
#endif

namespace tona::audio {

#if defined(__APPLE__)

namespace {

constexpr UInt32 kAppleReadFrames = 4096;

struct MemAudioView {
    const uint8_t* data = nullptr;
    size_t size = 0;
};

OSStatus mem_read_proc(void* client_data, SInt64 in_pos, UInt32 req_count, void* out_buf, UInt32* actual_count) {
    const auto* view = static_cast<const MemAudioView*>(client_data);
    if (in_pos < 0 || static_cast<uint64_t>(in_pos) > view->size) {
        *actual_count = 0;
        return kAudioFileEndOfFileError;
    }
    const size_t avail = view->size - static_cast<size_t>(in_pos);
    const size_t n = std::min<size_t>(avail, req_count);
    if (n > 0) std::memcpy(out_buf, view->data + static_cast<size_t>(in_pos), n);
    *actual_count = static_cast<UInt32>(n);
    return noErr;
}

SInt64 mem_size_proc(void* client_data) {
    return static_cast<SInt64>(static_cast<const MemAudioView*>(client_data)->size);
}

AudioFileTypeID apple_type_hint(AudioContainer container, const std::string& filename) {
    if (container == AudioContainer::AacAdts) return kAudioFileAAC_ADTSType;
    if (container == AudioContainer::AiffCaf) {
        if (filename.ends_with(".caf") || filename.ends_with(".CAF")) return kAudioFileCAFType;
        return kAudioFileAIFFType;
    }
    if (container == AudioContainer::Mp4M4a) {
        if (filename.ends_with(".mp4") || filename.ends_with(".MP4")) return kAudioFileMPEG4Type;
        return kAudioFileM4AType;
    }
    return 0;
}

struct AppleAudioHandles {
    AudioFileID file = nullptr;
    ExtAudioFileRef ext = nullptr;
    ~AppleAudioHandles() {
        if (ext) ExtAudioFileDispose(ext);
        if (file) AudioFileClose(file);
    }
};

AudioStreamBasicDescription target_pcm16k_asbd() {
    AudioStreamBasicDescription fmt{};
    fmt.mSampleRate = static_cast<Float64>(kTargetSampleRate);
    fmt.mFormatID = kAudioFormatLinearPCM;
    fmt.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
    fmt.mFramesPerPacket = 1;
    fmt.mChannelsPerFrame = 1;
    fmt.mBitsPerChannel = 32;
    fmt.mBytesPerFrame = sizeof(float);
    fmt.mBytesPerPacket = sizeof(float);
    return fmt;
}

bool open_apple_ext_file(MemAudioView& view, AudioFileTypeID hint, AppleAudioHandles& handles, AudioError& err) {
    OSStatus st =
        AudioFileOpenWithCallbacks(&view, mem_read_proc, nullptr, mem_size_proc, nullptr, hint, &handles.file);
    if (st != noErr && hint != 0) {
        st = AudioFileOpenWithCallbacks(&view, mem_read_proc, nullptr, mem_size_proc, nullptr, 0, &handles.file);
    }
    if (st != noErr || !handles.file) {
        err = {AudioErrorKind::InvalidInput, "audio_decode_failed",
               "AudioToolbox could not open the uploaded audio stream"};
        return false;
    }
    if (ExtAudioFileWrapAudioFileID(handles.file, false, &handles.ext) != noErr || !handles.ext) {
        err = {AudioErrorKind::InvalidInput, "audio_decode_failed", "AudioToolbox could not initialize audio decoder"};
        return false;
    }
    AudioStreamBasicDescription src_fmt{};
    UInt32 prop_size = sizeof(src_fmt);
    const bool got_fmt =
        ExtAudioFileGetProperty(handles.ext, kExtAudioFileProperty_FileDataFormat, &prop_size, &src_fmt) == noErr;
    const bool valid_ch =
        src_fmt.mChannelsPerFrame >= 1 && src_fmt.mChannelsPerFrame <= static_cast<UInt32>(kMaxChannels);
    const bool valid_rate = src_fmt.mSampleRate >= static_cast<Float64>(kMinSampleRate) &&
                            src_fmt.mSampleRate <= static_cast<Float64>(kMaxSampleRate);
    if (!got_fmt || !valid_ch || !valid_rate) {
        err = {AudioErrorKind::InvalidInput, "audio_decode_failed",
               "Audio stream has unsupported channel count or sample rate"};
        return false;
    }
    AudioStreamBasicDescription dst_fmt = target_pcm16k_asbd();
    if (ExtAudioFileSetProperty(handles.ext, kExtAudioFileProperty_ClientDataFormat, sizeof(dst_fmt), &dst_fmt) !=
        noErr) {
        err = {AudioErrorKind::InvalidInput, "audio_decode_failed",
               "AudioToolbox could not configure 16 kHz mono float conversion"};
        return false;
    }
    return true;
}

}  // namespace

AudioResult<std::vector<float>> decode_platform_pcm16k(std::string_view bytes, const std::string& filename,
                                                       AudioContainer container, size_t max_output_samples) {
    AudioResult<std::vector<float>> res;
    const size_t limit = std::min(max_output_samples, kMaxDecodedSamples);
    MemAudioView view{reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size()};
    AppleAudioHandles handles;
    if (!open_apple_ext_file(view, apple_type_hint(container, filename), handles, res.error)) return res;

    std::vector<float> chunk(kAppleReadFrames);
    while (true) {
        AudioBufferList abl{};
        abl.mNumberBuffers = 1;
        abl.mBuffers[0].mNumberChannels = 1;
        abl.mBuffers[0].mDataByteSize = static_cast<UInt32>(chunk.size() * sizeof(float));
        abl.mBuffers[0].mData = chunk.data();
        UInt32 frames = kAppleReadFrames;
        if (ExtAudioFileRead(handles.ext, &frames, &abl) != noErr) {
            res.value.clear();
            res.error = {AudioErrorKind::InvalidInput, "audio_decode_failed",
                         "AudioToolbox failed while decoding audio frames"};
            return res;
        }
        if (frames == 0) break;
        if (static_cast<size_t>(frames) > limit - res.value.size()) {
            res.value.clear();
            res.error = {AudioErrorKind::PayloadTooLarge, "audio_too_long",
                         "Decoded audio exceeds maximum supported duration"};
            return res;
        }
        for (UInt32 i = 0; i < frames; i++) {
            const float s = chunk[i];
            res.value.push_back(std::isfinite(s) ? std::clamp(s, -1.0f, 1.0f) : 0.0f);
        }
    }
    if (res.value.empty()) {
        res.error = {AudioErrorKind::InvalidInput, "audio_decode_failed", "Decoded audio contains no samples"};
    }
    return res;
}

#elif defined(_WIN32)

namespace {

template <class T>
struct ComPtr {
    T* ptr = nullptr;
    ComPtr() = default;
    ~ComPtr() { reset(); }
    ComPtr(const ComPtr&) = delete;
    ComPtr& operator=(const ComPtr&) = delete;
    void reset() {
        if (ptr) {
            ptr->Release();
            ptr = nullptr;
        }
    }
    T* operator->() const { return ptr; }
    T** put() {
        reset();
        return &ptr;
    }
};

struct ComScope {
    bool initialized = false;
    bool ok = false;
    ComScope() {
        const HRESULT hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        if (hr == S_OK || hr == S_FALSE) {
            initialized = true;
            ok = true;
        } else if (hr == RPC_E_CHANGED_MODE) {
            ok = true;
        }
    }
    ~ComScope() {
        if (initialized) CoUninitialize();
    }
};

struct MfApi {
    using StartupFn = HRESULT(STDAPICALLTYPE*)(ULONG, DWORD);
    using ShutdownFn = HRESULT(STDAPICALLTYPE*)();
    using ByteStreamFn = HRESULT(STDAPICALLTYPE*)(IStream*, IMFByteStream**);
    using MediaTypeFn = HRESULT(STDAPICALLTYPE*)(IMFMediaType**);
    using SourceReaderFn = HRESULT(STDAPICALLTYPE*)(IMFByteStream*, IMFAttributes*, IMFSourceReader**);

    HMODULE mfplat = nullptr;
    HMODULE mfreadwrite = nullptr;
    StartupFn startup = nullptr;
    ShutdownFn shutdown = nullptr;
    ByteStreamFn create_bytestream = nullptr;
    MediaTypeFn create_media_type = nullptr;
    SourceReaderFn create_source_reader = nullptr;
    bool started = false;

    ~MfApi() {
        if (started && shutdown) shutdown();
        if (mfreadwrite) FreeLibrary(mfreadwrite);
        if (mfplat) FreeLibrary(mfplat);
    }

    bool load() {
        // Load exclusively from System32 so release binaries carry no hard import on mfplat/mfreadwrite (Windows N)
        // and cannot be hijacked via current-directory DLL search order.
        mfplat = LoadLibraryExW(L"mfplat.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        mfreadwrite = LoadLibraryExW(L"mfreadwrite.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!mfplat || !mfreadwrite) return false;
        startup = reinterpret_cast<StartupFn>(GetProcAddress(mfplat, "MFStartup"));
        shutdown = reinterpret_cast<ShutdownFn>(GetProcAddress(mfplat, "MFShutdown"));
        create_bytestream = reinterpret_cast<ByteStreamFn>(GetProcAddress(mfplat, "MFCreateMFByteStreamOnStream"));
        create_media_type = reinterpret_cast<MediaTypeFn>(GetProcAddress(mfplat, "MFCreateMediaType"));
        create_source_reader =
            reinterpret_cast<SourceReaderFn>(GetProcAddress(mfreadwrite, "MFCreateSourceReaderFromByteStream"));
        if (!startup || !shutdown || !create_bytestream || !create_media_type || !create_source_reader) return false;
        if (FAILED(startup(MF_VERSION, MFSTARTUP_LITE))) return false;
        started = true;
        return true;
    }
};

const wchar_t* win_origin_name(AudioContainer container) {
    if (container == AudioContainer::AacAdts) return L"input.aac";
    if (container == AudioContainer::AiffCaf) return L"input.aiff";
    return L"input.m4a";
}

bool create_memory_bytestream(const MfApi& mf, std::string_view bytes, AudioContainer container,
                              ComPtr<IMFByteStream>& out_bs) {
    if (bytes.empty()) return false;
    HGLOBAL hmem = GlobalAlloc(GMEM_MOVEABLE, bytes.size());
    if (!hmem) return false;
    void* dst = GlobalLock(hmem);
    if (!dst) {
        GlobalFree(hmem);
        return false;
    }
    std::memcpy(dst, bytes.data(), bytes.size());
    GlobalUnlock(hmem);
    ComPtr<IStream> istream;
    if (FAILED(CreateStreamOnHGlobal(hmem, TRUE, istream.put()))) {
        GlobalFree(hmem);
        return false;
    }
    if (FAILED(mf.create_bytestream(istream.ptr, out_bs.put()))) return false;
    ComPtr<IMFAttributes> attrs;
    if (SUCCEEDED(out_bs->QueryInterface(IID_PPV_ARGS(attrs.put()))) && attrs.ptr) {
        (void)attrs->SetString(MF_BYTESTREAM_ORIGIN_NAME, win_origin_name(container));
    }
    return true;
}

bool read_current_audio_format(IMFSourceReader* reader, int& out_channels, int& out_rate) {
    const auto first_audio = static_cast<DWORD>(MF_SOURCE_READER_FIRST_AUDIO_STREAM);
    ComPtr<IMFMediaType> current;
    if (FAILED(reader->GetCurrentMediaType(first_audio, current.put()))) return false;
    GUID subtype{};
    if (FAILED(current->GetGUID(MF_MT_SUBTYPE, &subtype)) || !IsEqualGUID(subtype, MFAudioFormat_Float)) return false;
    UINT32 ch = 0;
    UINT32 rate = 0;
    const bool got = SUCCEEDED(current->GetUINT32(MF_MT_AUDIO_NUM_CHANNELS, &ch)) &&
                     SUCCEEDED(current->GetUINT32(MF_MT_AUDIO_SAMPLES_PER_SECOND, &rate));
    const bool valid_ch = ch >= 1 && ch <= static_cast<UINT32>(kMaxChannels);
    const bool valid_rate = rate >= static_cast<UINT32>(kMinSampleRate) && rate <= static_cast<UINT32>(kMaxSampleRate);
    if (!got || !valid_ch || !valid_rate) return false;
    out_channels = static_cast<int>(ch);
    out_rate = static_cast<int>(rate);
    return true;
}

bool configure_float_reader(const MfApi& mf, IMFSourceReader* reader, int& out_channels, int& out_rate) {
    const auto all_streams = static_cast<DWORD>(MF_SOURCE_READER_ALL_STREAMS);
    const auto first_audio = static_cast<DWORD>(MF_SOURCE_READER_FIRST_AUDIO_STREAM);
    if (FAILED(reader->SetStreamSelection(all_streams, FALSE))) return false;
    if (FAILED(reader->SetStreamSelection(first_audio, TRUE))) return false;
    ComPtr<IMFMediaType> partial;
    if (FAILED(mf.create_media_type(partial.put()))) return false;
    if (FAILED(partial->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Audio))) return false;
    if (FAILED(partial->SetGUID(MF_MT_SUBTYPE, MFAudioFormat_Float))) return false;
    if (FAILED(reader->SetCurrentMediaType(first_audio, nullptr, partial.ptr))) return false;
    return read_current_audio_format(reader, out_channels, out_rate);
}

struct MfReadState {
    int channels = 0;
    int rate = 0;
    size_t max_out = 0;
    bool emitted = false;
};

bool apply_mf_media_type_change(IMFSourceReader* reader, MfReadState& state, StreamingResampler& resampler) {
    int new_ch = 0;
    int new_rate = 0;
    if (!read_current_audio_format(reader, new_ch, new_rate)) return false;
    if (new_ch == state.channels && new_rate == state.rate) return true;
    // HE-AAC/SBR/PS streams announce the real output rate and channel count before emitting samples; reject
    // incompatible format switches mid-stream instead of misinterpreting interleaved float frames.
    if (state.emitted) return false;
    state.channels = new_ch;
    state.rate = new_rate;
    resampler = StreamingResampler(state.rate, kTargetSampleRate, state.max_out);
    return true;
}

bool read_mf_samples(IMFSourceReader* reader, MfReadState& state, StreamingResampler& resampler) {
    const auto first_audio = static_cast<DWORD>(MF_SOURCE_READER_FIRST_AUDIO_STREAM);
    std::vector<float> mono;
    while (true) {
        DWORD flags = 0;
        ComPtr<IMFSample> sample;
        if (FAILED(reader->ReadSample(first_audio, 0, nullptr, &flags, nullptr, sample.put()))) return false;
        if ((flags & MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED) != 0 &&
            !apply_mf_media_type_change(reader, state, resampler)) {
            return false;
        }
        if ((flags & MF_SOURCE_READERF_ENDOFSTREAM) != 0) break;
        if (!sample.ptr) continue;
        ComPtr<IMFMediaBuffer> buf;
        if (FAILED(sample->ConvertToContiguousBuffer(buf.put()))) return false;
        BYTE* raw = nullptr;
        DWORD cur_len = 0;
        if (FAILED(buf->Lock(&raw, nullptr, &cur_len))) return false;
        const size_t frame_bytes = sizeof(float) * static_cast<size_t>(state.channels);
        const size_t frames = static_cast<size_t>(cur_len) / frame_bytes;
        if (frames > 0) {
            std::vector<float> aligned(frames * static_cast<size_t>(state.channels));
            std::memcpy(aligned.data(), raw, frames * frame_bytes);
            mix_interleaved_to_mono(aligned.data(), frames, state.channels, mono);
            (void)buf->Unlock();
            if (!resampler.push(mono.data(), mono.size())) return false;
            state.emitted = true;
        } else {
            (void)buf->Unlock();
        }
    }
    return true;
}

}  // namespace

AudioResult<std::vector<float>> decode_platform_pcm16k(std::string_view bytes, const std::string& /*filename*/,
                                                       AudioContainer container, size_t max_output_samples) {
    AudioResult<std::vector<float>> res;
    ComScope com;
    MfApi mf;
    if (!com.ok || !mf.load()) {
        res.error = {AudioErrorKind::UnsupportedFormat, "unsupported_audio_format",
                     "Windows Media Foundation is unavailable on this system. Convert this file to WAV, MP3, FLAC, "
                     "OGG Vorbis, or OGG Opus before transcribing."};
        return res;
    }
    ComPtr<IMFByteStream> bs;
    ComPtr<IMFSourceReader> reader;
    if (!create_memory_bytestream(mf, bytes, container, bs) ||
        FAILED(mf.create_source_reader(bs.ptr, nullptr, reader.put()))) {
        res.error = {AudioErrorKind::InvalidInput, "audio_decode_failed",
                     "Media Foundation could not open the uploaded audio stream"};
        return res;
    }
    MfReadState state;
    state.max_out = std::min(max_output_samples, kMaxDecodedSamples);
    if (!configure_float_reader(mf, reader.ptr, state.channels, state.rate)) {
        res.error = {AudioErrorKind::InvalidInput, "audio_decode_failed",
                     "Media Foundation could not decode the uploaded audio stream"};
        return res;
    }
    StreamingResampler resampler(state.rate, kTargetSampleRate, state.max_out);
    const bool read_ok = read_mf_samples(reader.ptr, state, resampler);
    if (resampler.overflowed() || (read_ok && !resampler.finish())) {
        res.error = {AudioErrorKind::PayloadTooLarge, "audio_too_long",
                     "Decoded audio exceeds maximum supported duration"};
        return res;
    }
    if (!read_ok || resampler.output().empty()) {
        res.error = {AudioErrorKind::InvalidInput, "audio_decode_failed", "Media Foundation decoded no audio samples"};
        return res;
    }
    res.value = std::move(resampler.output());
    return res;
}

#else

AudioResult<std::vector<float>> decode_platform_pcm16k(std::string_view /*bytes*/, const std::string& /*filename*/,
                                                       AudioContainer container, size_t /*max_output_samples*/) {
    // No MIT/BSD/Apache-2.0 AAC/M4A decoder exists on Linux without copyleft (FAAD2 GPL, FFmpeg LGPL/GPL) or
    // non-free licenses (fdk-aac). Report supported built-in formats honestly.
    AudioResult<std::vector<float>> res;
    res.error = {AudioErrorKind::UnsupportedFormat, "unsupported_audio_format",
                 std::string("Unsupported audio format (") + container_name(container) +
                     "). Built-in decoding on Linux supports WAV, MP3, FLAC, OGG Vorbis, and OGG Opus. Convert this "
                     "file to WAV, MP3, FLAC, OGG Vorbis, or OGG Opus before transcribing."};
    return res;
}

#endif

}  // namespace tona::audio
