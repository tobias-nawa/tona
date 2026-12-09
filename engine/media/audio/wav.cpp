// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "media/audio/wav.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numbers>

#include "media/audio/ffmpeg_decode.h"

namespace tona::audio {

namespace {

constexpr uint16_t kWavFmtPcm = 1;
constexpr uint16_t kWavFmtFloat = 3;
constexpr uint16_t kWavFmtExtensible = 0xFFFE;

static_assert(kMaxDecodedSamples <= static_cast<size_t>(std::numeric_limits<int>::max()),
              "kMaxDecodedSamples must fit in int32 for C ABI");

struct WavFormat {
    uint16_t tag = 0;
    uint16_t channels = 0;
    uint32_t sample_rate = 0;
    uint16_t bits_per_sample = 0;
    bool valid = false;
};

uint16_t read_u16_le(const uint8_t* p) { return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8)); }

uint32_t read_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

int32_t read_s24_le(const uint8_t* p) {
    const uint32_t raw =
        static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16);
    return (raw & 0x800000U) != 0 ? static_cast<int32_t>(raw | 0xFF000000U) : static_cast<int32_t>(raw);
}

bool parse_fmt_chunk(const uint8_t* data, size_t size, WavFormat& fmt, std::string& err) {
    if (size < 16) {
        err = "WAV fmt chunk is truncated";
        return false;
    }
    fmt.tag = read_u16_le(data);
    fmt.channels = read_u16_le(data + 2);
    fmt.sample_rate = read_u32_le(data + 4);
    fmt.bits_per_sample = read_u16_le(data + 14);
    if (fmt.tag == kWavFmtExtensible) {
        if (size < 40) {
            err = "WAV extensible fmt chunk is truncated";
            return false;
        }
        fmt.tag = read_u16_le(data + 24);
    }
    if (fmt.channels == 0 || fmt.channels > 16) {
        err = "WAV channel count is out of range (1..16)";
        return false;
    }
    if (fmt.sample_rate < 1000 || fmt.sample_rate > 384000) {
        err = "WAV sample rate is out of range (1000..384000 Hz)";
        return false;
    }
    const bool pcm_ok = fmt.tag == kWavFmtPcm && (fmt.bits_per_sample == 8 || fmt.bits_per_sample == 16 ||
                                                  fmt.bits_per_sample == 24 || fmt.bits_per_sample == 32);
    const bool flt_ok = fmt.tag == kWavFmtFloat && fmt.bits_per_sample == 32;
    if (!pcm_ok && !flt_ok) {
        err = "WAV encoding must be 8/16/24/32-bit PCM or 32-bit IEEE float";
        return false;
    }
    fmt.valid = true;
    return true;
}

float decode_sample(const uint8_t* p, const WavFormat& fmt) {
    if (fmt.tag == kWavFmtFloat) {
        float v = 0.0f;
        std::memcpy(&v, p, sizeof(float));
        return std::isfinite(v) ? std::clamp(v, -1.0f, 1.0f) : 0.0f;
    }
    if (fmt.bits_per_sample == 8) return (static_cast<float>(p[0]) - 128.0f) / 128.0f;
    if (fmt.bits_per_sample == 16) {
        const auto s = static_cast<int16_t>(read_u16_le(p));
        return static_cast<float>(s) / 32768.0f;
    }
    if (fmt.bits_per_sample == 24) return static_cast<float>(read_s24_le(p)) / 8388608.0f;
    const auto s = static_cast<int32_t>(read_u32_le(p));
    return static_cast<float>(static_cast<double>(s) / 2147483648.0);
}

std::vector<float> decode_frames(const uint8_t* data, size_t size, const WavFormat& fmt) {
    const size_t bps = fmt.bits_per_sample / 8;
    const size_t frame_bytes = bps * fmt.channels;
    const size_t n_frames = size / frame_bytes;
    if (n_frames == 0 || n_frames > kMaxDecodedSamples) return {};
    std::vector<float> out(n_frames);
    const float inv_ch = 1.0f / static_cast<float>(fmt.channels);
    for (size_t i = 0; i < n_frames; i++) {
        float sum = 0.0f;
        const uint8_t* frame = data + i * frame_bytes;
        for (size_t c = 0; c < fmt.channels; c++) sum += decode_sample(frame + c * bps, fmt);
        out[i] = sum * inv_ch;
    }
    return out;
}

double sinc(double x) {
    if (std::abs(x) < 1e-12) return 1.0;
    const double px = std::numbers::pi * x;
    return std::sin(px) / px;
}

}  // namespace

bool is_wav_container(std::string_view bytes) {
    return bytes.size() >= 12 && bytes.starts_with("RIFF") && bytes.substr(8, 4) == "WAVE";
}

AudioResult<PcmAudio> decode_wav_mono(std::string_view bytes) {
    AudioResult<PcmAudio> res;
    if (!is_wav_container(bytes)) {
        res.error = {AudioErrorKind::InvalidInput, "invalid_wav", "Input is not a valid RIFF/WAVE file"};
        return res;
    }
    const auto* raw = reinterpret_cast<const uint8_t*>(bytes.data());
    WavFormat fmt;
    const uint8_t* pcm_ptr = nullptr;
    size_t pcm_size = 0;
    size_t pos = 12;
    while (pos + 8 <= bytes.size()) {
        const std::string_view id(bytes.data() + pos, 4);
        const uint32_t chunk_size = read_u32_le(raw + pos + 4);
        pos += 8;
        const size_t avail = std::min<size_t>(chunk_size, bytes.size() - pos);
        if (id == "fmt ") {
            std::string err;
            if (!parse_fmt_chunk(raw + pos, avail, fmt, err)) {
                res.error = {AudioErrorKind::InvalidInput, "invalid_wav", err};
                return res;
            }
        } else if (id == "data") {
            pcm_ptr = raw + pos;
            pcm_size = avail;
            break;
        }
        pos += avail + (chunk_size & 1U);  // RIFF chunks are word-aligned
    }
    if (!fmt.valid || !pcm_ptr) {
        res.error = {AudioErrorKind::InvalidInput, "invalid_wav", "WAV file is missing fmt or data chunk"};
        return res;
    }
    const size_t frame_bytes = static_cast<size_t>(fmt.bits_per_sample / 8) * static_cast<size_t>(fmt.channels);
    if (pcm_size < frame_bytes) {
        res.error = {AudioErrorKind::InvalidInput, "empty_audio", "WAV data chunk contains no audio frames"};
        return res;
    }
    if (pcm_size / frame_bytes > kMaxDecodedSamples) {
        res.error = {AudioErrorKind::PayloadTooLarge, "audio_too_long", "WAV audio exceeds maximum supported duration"};
        return res;
    }
    res.value.sample_rate = static_cast<int>(fmt.sample_rate);
    res.value.samples = decode_frames(pcm_ptr, pcm_size, fmt);
    return res;
}

std::vector<float> resample_mono(const std::vector<float>& input, int src_rate, int target_rate) {
    if (input.empty() || src_rate <= 0 || target_rate <= 0) return {};
    if (input.size() > kMaxDecodedSamples) return {};
    if (src_rate == target_rate) return input;
    const double ratio = static_cast<double>(target_rate) / static_cast<double>(src_rate);
    const double exact_len = static_cast<double>(input.size()) * ratio;
    if (!std::isfinite(exact_len) || exact_len > static_cast<double>(kMaxDecodedSamples)) return {};
    const size_t out_len = std::max<size_t>(1, static_cast<size_t>(std::llround(exact_len)));
    if (out_len > kMaxDecodedSamples) return {};
    std::vector<float> out(out_len, 0.0f);
    // Lanczos-3 windowed sinc; scale cutoff when downsampling to prevent aliasing above target Nyquist.
    constexpr int kLobes = 3;
    const double scale = std::min(1.0, ratio);
    const double support = static_cast<double>(kLobes) / scale;
    const int64_t n_in = static_cast<int64_t>(input.size());
    for (size_t i = 0; i < out_len; i++) {
        const double center = (static_cast<double>(i) + 0.5) / ratio - 0.5;
        const int64_t lo = std::max<int64_t>(0, static_cast<int64_t>(std::ceil(center - support)));
        const int64_t hi = std::min<int64_t>(n_in - 1, static_cast<int64_t>(std::floor(center + support)));
        double acc = 0.0;
        double wsum = 0.0;
        for (int64_t j = lo; j <= hi; j++) {
            const double d = (static_cast<double>(j) - center) * scale;
            const double w = sinc(d) * sinc(d / kLobes);
            acc += static_cast<double>(input[static_cast<size_t>(j)]) * w;
            wsum += w;
        }
        out[i] = wsum > 1e-12 ? static_cast<float>(acc / wsum) : 0.0f;
    }
    return out;
}

AudioResult<std::vector<float>> decode_audio_to_pcm16k(std::string_view bytes, const std::string& filename) {
    AudioResult<std::vector<float>> res;
    if (bytes.empty()) {
        res.error = {AudioErrorKind::InvalidInput, "empty_audio", "Uploaded audio file is empty"};
        return res;
    }
    if (is_wav_container(bytes)) {
        auto wav = decode_wav_mono(bytes);
        if (!wav.ok()) {
            res.error = std::move(wav.error);
            return res;
        }
        const double ratio = static_cast<double>(kTargetSampleRate) / static_cast<double>(wav.value.sample_rate);
        if (static_cast<double>(wav.value.samples.size()) * ratio > static_cast<double>(kMaxDecodedSamples)) {
            res.error = {AudioErrorKind::PayloadTooLarge, "audio_too_long",
                         "Decoded audio exceeds maximum supported duration"};
            return res;
        }
        res.value = resample_mono(wav.value.samples, wav.value.sample_rate, kTargetSampleRate);
        if (res.value.empty()) {
            res.error = {AudioErrorKind::PayloadTooLarge, "audio_too_long",
                         "Decoded audio exceeds maximum supported duration"};
            return res;
        }
        return res;
    }
    return decode_with_ffmpeg(bytes, filename);
}

}  // namespace tona::audio
