// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "media/audio/wav.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <random>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "base/env.h"

namespace tona::audio {

namespace {

constexpr uint16_t kWavFmtPcm = 1;
constexpr uint16_t kWavFmtFloat = 3;
constexpr uint16_t kWavFmtExtensible = 0xFFFE;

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

std::string temp_audio_path(const std::string& filename) {
    std::random_device rd;
    const uint64_t token = (static_cast<uint64_t>(rd()) << 32) | rd();
    std::string ext = ".bin";
    if (!filename.empty()) {
        const std::string candidate = std::filesystem::path(filename).extension().string();
        if (candidate.size() >= 2 && candidate.size() <= 8) {
            const bool safe = std::all_of(candidate.begin() + 1, candidate.end(),
                                          [](unsigned char c) { return std::isalnum(c) != 0; });
            if (safe) ext = candidate;
        }
    }
    std::error_code ec;
    const auto base = std::filesystem::temp_directory_path(ec);
    return (base / ("tona-audio-" + std::to_string(token) + ext)).string();
}

struct ScopedFile {
    std::string path;
    ~ScopedFile() {
        if (!path.empty()) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    }
};

#ifndef _WIN32
constexpr size_t kMaxDecodedSamples = 16000ULL * 3600ULL * 6ULL;  // 6 hours at 16 kHz (~1.38 GB float32)

// Spawns ffmpeg directly without a shell so filenames and environment paths cannot inject commands.
bool run_ffmpeg_posix(const std::string& bin, const std::string& input_path, std::string& pcm_bytes, bool& not_found) {
    int pipefd[2];
    if (pipe(pipefd) != 0) return false;
    const pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]);
        close(pipefd[1]);
        return false;
    }
    if (pid == 0) {
        close(pipefd[0]);
        dup2(pipefd[1], STDOUT_FILENO);
        close(pipefd[1]);
        FILE* devnull = std::fopen("/dev/null", "w");
        if (devnull) {
            dup2(fileno(devnull), STDERR_FILENO);
            std::fclose(devnull);
        }
        const char* argv[] = {bin.c_str(), "-nostdin", "-v",      "error",     "-i",  input_path.c_str(),
                              "-f",        "f32le",    "-acodec", "pcm_f32le", "-ac", "1",
                              "-ar",       "16000",    "pipe:1",  nullptr};
        execvp(bin.c_str(), const_cast<char* const*>(argv));
        _exit(errno == ENOENT ? 127 : 126);
    }
    close(pipefd[1]);
    char buf[16384];
    for (;;) {
        const ssize_t n = read(pipefd[0], buf, sizeof(buf));
        if (n <= 0) break;
        if (pcm_bytes.size() + static_cast<size_t>(n) > kMaxDecodedSamples * sizeof(float)) {
            close(pipefd[0]);
            waitpid(pid, nullptr, 0);
            return false;
        }
        pcm_bytes.append(buf, static_cast<size_t>(n));
    }
    close(pipefd[0]);
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) return false;
    if (WIFEXITED(status) && WEXITSTATUS(status) == 127) {
        not_found = true;
        return false;
    }
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}
#endif

AudioResult<std::vector<float>> decode_with_ffmpeg(std::string_view bytes, const std::string& filename) {
    AudioResult<std::vector<float>> res;
    const char* env_bin = tona::env::text("TONA_FFMPEG_BIN");
    const std::string bin = (env_bin && *env_bin) ? std::string(env_bin) : std::string("ffmpeg");
    if (bin == "none") {
        res.error = {AudioErrorKind::UnsupportedFormat, "unsupported_audio_format",
                     "Unsupported audio format. WAV files work built-in; install ffmpeg to transcribe MP3, M4A, OGG, "
                     "FLAC, MP4, or MKV files."};
        return res;
    }
    ScopedFile tmp{temp_audio_path(filename)};
    {
        std::ofstream out(tmp.path, std::ios::binary);
        if (!out) {
            res.error = {AudioErrorKind::InferenceFailed, "audio_temp_failed",
                         "Could not write temporary file for audio decoding"};
            return res;
        }
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    }
#ifdef _WIN32
    res.error = {AudioErrorKind::UnsupportedFormat, "unsupported_audio_format",
                 "Unsupported audio format. WAV files work built-in; convert MP3, M4A, OGG, FLAC, MP4, or MKV to "
                 "16 kHz WAV with ffmpeg before transcribing."};
    return res;
#else
    std::string raw_pcm;
    bool not_found = false;
    if (!run_ffmpeg_posix(bin, tmp.path, raw_pcm, not_found)) {
        if (not_found) {
            res.error = {AudioErrorKind::UnsupportedFormat, "unsupported_audio_format",
                         "Unsupported audio format. WAV files work built-in; install ffmpeg to transcribe MP3, M4A, "
                         "OGG, FLAC, MP4, or MKV files."};
        } else {
            res.error = {AudioErrorKind::InvalidInput, "audio_decode_failed",
                         "ffmpeg could not decode the uploaded audio file"};
        }
        return res;
    }
    const size_t n = raw_pcm.size() / sizeof(float);
    if (n == 0) {
        res.error = {AudioErrorKind::InvalidInput, "empty_audio", "Decoded audio contains no samples"};
        return res;
    }
    res.value.resize(n);
    std::memcpy(res.value.data(), raw_pcm.data(), n * sizeof(float));
    return res;
#endif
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
    res.value.sample_rate = static_cast<int>(fmt.sample_rate);
    res.value.samples = decode_frames(pcm_ptr, pcm_size, fmt);
    return res;
}

std::vector<float> resample_mono(const std::vector<float>& input, int src_rate, int target_rate) {
    if (input.empty() || src_rate <= 0 || target_rate <= 0) return {};
    if (src_rate == target_rate) return input;
    const double ratio = static_cast<double>(target_rate) / static_cast<double>(src_rate);
    const size_t out_len = std::max<size_t>(1, static_cast<size_t>(std::llround(input.size() * ratio)));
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
        res.value = resample_mono(wav.value.samples, wav.value.sample_rate, kTargetSampleRate);
        return res;
    }
    return decode_with_ffmpeg(bytes, filename);
}

}  // namespace tona::audio
