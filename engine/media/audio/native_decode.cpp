// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "media/audio/native_decode.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>

#include "media/audio/aac_system.h"
#include "media/audio/container_decode.h"
#include "media/audio/opus_decode.h"

namespace tona::audio {

namespace {

AudioContainer detect_ogg_codec(std::string_view bytes) {
    // An OggS page header is 27 bytes plus segment_count lace bytes, followed by the first packet payload.
    if (bytes.size() < 28) return AudioContainer::Unknown;
    const size_t seg_count = static_cast<unsigned char>(bytes[26]);
    const size_t payload_off = 27 + seg_count;
    if (payload_off >= bytes.size()) return AudioContainer::Unknown;
    const std::string_view head = bytes.substr(payload_off, std::min<size_t>(16, bytes.size() - payload_off));
    if (head.size() >= 7 && head[0] == '\x01' && head.substr(1, 6) == "vorbis") return AudioContainer::OggVorbis;
    if (head.size() >= 8 && head.starts_with("OpusHead")) return AudioContainer::OggOpus;
    if (head.size() >= 5 && head[0] == '\x7f' && head.substr(1, 4) == "FLAC") return AudioContainer::Flac;
    return AudioContainer::Unknown;
}

bool has_ebml_magic(std::string_view bytes) {
    return bytes.size() >= 4 && static_cast<unsigned char>(bytes[0]) == 0x1A &&
           static_cast<unsigned char>(bytes[1]) == 0x45 && static_cast<unsigned char>(bytes[2]) == 0xDF &&
           static_cast<unsigned char>(bytes[3]) == 0xA3;
}

bool has_aiff_or_caf_magic(std::string_view bytes) {
    if (bytes.size() >= 4 && bytes.starts_with("caff")) return true;
    return bytes.size() >= 12 && bytes.starts_with("FORM") &&
           (bytes.substr(8, 4) == "AIFF" || bytes.substr(8, 4) == "AIFC");
}

AudioContainer detect_mpeg_magic(std::string_view bytes) {
    if (bytes.size() >= 3 && bytes.starts_with("ID3")) return AudioContainer::Mp3;
    if (bytes.size() < 2 || static_cast<unsigned char>(bytes[0]) != 0xFF) return AudioContainer::Unknown;
    const auto b1 = static_cast<unsigned char>(bytes[1]);
    // ADTS AAC sync word uses layer bits 00 (0xFFF0/0xFFF8); MPEG audio frames use non-zero layer bits.
    if ((b1 & 0xF6U) == 0xF0U) return AudioContainer::AacAdts;
    if ((b1 & 0xE0U) == 0xE0U && (b1 & 0x06U) != 0x00U) return AudioContainer::Mp3;
    return AudioContainer::Unknown;
}

AudioContainer detect_by_magic(std::string_view bytes) {
    if (is_wav_container(bytes)) return AudioContainer::Wav;
    if (bytes.size() >= 4 && bytes.starts_with("fLaC")) return AudioContainer::Flac;
    if (bytes.size() >= 4 && bytes.starts_with("OggS")) return detect_ogg_codec(bytes);
    if (bytes.size() >= 8 && bytes.substr(4, 4) == "ftyp") return AudioContainer::Mp4M4a;
    if (has_ebml_magic(bytes)) return AudioContainer::WebmMkv;
    if (has_aiff_or_caf_magic(bytes)) return AudioContainer::AiffCaf;
    return detect_mpeg_magic(bytes);
}

std::string lower_extension(std::string_view filename) {
    if (filename.empty()) return {};
    std::string ext = std::filesystem::path(filename).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext;
}

AudioContainer detect_by_extension(std::string_view filename) {
    const std::string ext = lower_extension(filename);
    constexpr std::array<std::pair<std::string_view, AudioContainer>, 17> kExtMap = {{
        {".wav", AudioContainer::Wav},
        {".wave", AudioContainer::Wav},
        {".mp3", AudioContainer::Mp3},
        {".flac", AudioContainer::Flac},
        {".ogg", AudioContainer::OggVorbis},
        {".oga", AudioContainer::OggVorbis},
        {".opus", AudioContainer::OggOpus},
        {".m4a", AudioContainer::Mp4M4a},
        {".mp4", AudioContainer::Mp4M4a},
        {".mov", AudioContainer::Mp4M4a},
        {".m4b", AudioContainer::Mp4M4a},
        {".aac", AudioContainer::AacAdts},
        {".webm", AudioContainer::WebmMkv},
        {".mkv", AudioContainer::WebmMkv},
        {".aiff", AudioContainer::AiffCaf},
        {".aif", AudioContainer::AiffCaf},
        {".caf", AudioContainer::AiffCaf},
    }};
    for (const auto& [suffix, container] : kExtMap) {
        if (ext == suffix) return container;
    }
    return AudioContainer::Unknown;
}

AudioError make_unsupported_error(AudioContainer container) {
    return {AudioErrorKind::UnsupportedFormat, "unsupported_audio_format",
            "Unsupported audio format (" + std::string(container_name(container)) + "). Built-in decoding supports " +
                readable_formats_text() + ". Convert this file to one of them before transcribing."};
}

}  // namespace

AudioContainer detect_audio_container(std::string_view bytes, std::string_view filename) {
    const AudioContainer magic = detect_by_magic(bytes);
    if (magic != AudioContainer::Unknown) return magic;
    return detect_by_extension(filename);
}

std::vector<ReadableFormat> readable_formats() {
#if defined(__APPLE__)
    const bool aac = true;  // AudioToolbox
#else
    const bool aac = aac_system_available();
#endif
    return {{"WAV", true},         {"MP3", true},
            {"FLAC", true},        {"OGG Vorbis", true},
            {"OGG Opus", true},    {"AIFF", true},
            {"CAF", true},         {"WebM with Opus", true},
            {"ALAC in M4A", true}, {"AAC in ADTS, M4A, and MP4", aac}};
}

std::string readable_formats_text() {
    std::string text;
    for (const ReadableFormat& f : readable_formats()) {
        if (!f.available) continue;
        if (!text.empty()) text += ", ";
        text += f.name;
    }
    return text;
}

const char* container_name(AudioContainer container) {
    switch (container) {
        case AudioContainer::Wav:
            return "WAV";
        case AudioContainer::Mp3:
            return "MP3";
        case AudioContainer::Flac:
            return "FLAC";
        case AudioContainer::OggVorbis:
            return "OGG Vorbis";
        case AudioContainer::OggOpus:
            return "OGG Opus";
        case AudioContainer::Mp4M4a:
            return "M4A/MP4";
        case AudioContainer::AacAdts:
            return "AAC";
        case AudioContainer::WebmMkv:
            return "WebM/MKV";
        case AudioContainer::AiffCaf:
            return "AIFF/CAF";
        case AudioContainer::Unknown:
            return "unknown";
    }
    return "unknown";
}

void mix_interleaved_to_mono(const float* src, size_t frames, int channels, std::vector<float>& mono_out) {
    mono_out.resize(frames);
    if (frames == 0 || channels <= 0) return;
    const float inv_ch = 1.0f / static_cast<float>(channels);
    const auto ch = static_cast<size_t>(channels);
    for (size_t i = 0; i < frames; i++) {
        float sum = 0.0f;
        const float* frame = src + i * ch;
        for (size_t c = 0; c < ch; c++) {
            const float s = frame[c];
            sum += std::isfinite(s) ? std::clamp(s, -1.0f, 1.0f) : 0.0f;
        }
        mono_out[i] = sum * inv_ch;
    }
}

AudioResult<std::vector<float>> decode_native_audio(std::string_view bytes, const std::string& filename,
                                                    size_t max_output_samples) {
    AudioResult<std::vector<float>> res;
    const AudioContainer container = detect_audio_container(bytes, filename);
    switch (container) {
        case AudioContainer::Flac:
            return decode_flac_pcm16k(bytes, max_output_samples);
        case AudioContainer::OggVorbis:
            return decode_vorbis_pcm16k(bytes, max_output_samples);
        case AudioContainer::OggOpus:
            return decode_opus_pcm16k(bytes, max_output_samples);
        case AudioContainer::Mp3:
            return decode_mp3_pcm16k(bytes, max_output_samples);
        case AudioContainer::AiffCaf: {
            // The in-process reader is the same on every platform; macOS and Windows keep their OS decoder for the
            // codecs it does not read (for example u-law AIFF-C) and for any file it refuses.
            AudioResult<std::vector<float>> own = decode_aiff_caf_pcm16k(bytes, max_output_samples);
            if (own.ok() || own.error.kind != AudioErrorKind::UnsupportedFormat) return own;
            return decode_platform_pcm16k(bytes, filename, container, max_output_samples);
        }
        case AudioContainer::Mp4M4a:
            // ALAC is read in-process everywhere (Media Foundation has no ALAC decoder); AAC goes to the platform.
            if (mp4_holds_alac(bytes)) return decode_mp4_pcm16k(bytes, max_output_samples);
            return decode_platform_pcm16k(bytes, filename, container, max_output_samples);
        case AudioContainer::AacAdts:
            return decode_platform_pcm16k(bytes, filename, container, max_output_samples);
        case AudioContainer::Wav:
            res.error = {AudioErrorKind::InvalidInput, "invalid_wav", "Input is not a valid RIFF/WAVE file"};
            return res;
        case AudioContainer::WebmMkv:
            return decode_webm_pcm16k(bytes, max_output_samples);
        case AudioContainer::Unknown:
            res.error = make_unsupported_error(container);
            return res;
    }
    res.error = make_unsupported_error(AudioContainer::Unknown);
    return res;
}

}  // namespace tona::audio
