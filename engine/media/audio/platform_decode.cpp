// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Native OS in-memory audio decoders for M4A/AAC/MP4/AIFF/CAF on macOS (AudioToolbox). Linux and Windows read these
// formats with Tona's own readers; AAC runs in the helper process (aac_isolate.h).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "media/audio/container_decode.h"
#include "media/audio/native_decode.h"

#if defined(__APPLE__)
#include <AudioToolbox/AudioToolbox.h>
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

#else

AudioResult<std::vector<float>> decode_platform_pcm16k(std::string_view bytes, const std::string& /*filename*/,
                                                       AudioContainer container, size_t max_output_samples) {
    // AAC is decoded by the system decoder in a helper process (docs/use/media-formats.md); AIFF, CAF, and ALAC are
    // read in-process.
    return decode_container_pcm16k(bytes, container, max_output_samples);
}

#endif

}  // namespace tona::audio
