// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "media/audio/ffmpeg_decode.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <poll.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/syscall.h>
#endif
#endif

#include "base/env.h"
#include "media/audio/wav.h"

namespace tona::audio {

namespace {

constexpr int kFfmpegTimeoutMs = 60000;

std::string allowed_temp_ext(const std::string& filename) {
    if (filename.empty()) return ".bin";
    std::string ext = std::filesystem::path(filename).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    constexpr std::array<std::string_view, 10> kAllowed = {
        ".mp3", ".m4a", ".ogg", ".oga", ".opus", ".flac", ".webm", ".mp4", ".mkv", ".aac",
    };
    for (const std::string_view a : kAllowed) {
        if (ext == a) return ext;
    }
    return ".bin";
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

enum class CreateResult { Ok, Exists, Error };

#ifdef _WIN32
CreateResult create_exclusive_file(const std::string& candidate, std::string_view bytes, ScopedFile& out_file) {
    HANDLE h = CreateFileA(candidate.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        return GetLastError() == ERROR_FILE_EXISTS ? CreateResult::Exists : CreateResult::Error;
    }
    out_file.path = candidate;
    size_t written = 0;
    bool ok = true;
    while (written < bytes.size()) {
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(bytes.size() - written, 0x7fffffffU));
        DWORD n = 0;
        if (!WriteFile(h, bytes.data() + written, chunk, &n, nullptr) || n == 0) {
            ok = false;
            break;
        }
        written += n;
    }
    CloseHandle(h);
    return ok ? CreateResult::Ok : CreateResult::Error;
}
#else
CreateResult create_exclusive_file(const std::string& candidate, std::string_view bytes, ScopedFile& out_file) {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg)
    const int fd =
        ::open(candidate.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, static_cast<mode_t>(0600));
    if (fd < 0) return errno == EEXIST ? CreateResult::Exists : CreateResult::Error;
    out_file.path = candidate;
    (void)::fchmod(fd, static_cast<mode_t>(0600));
    size_t written = 0;
    bool ok = true;
    while (written < bytes.size()) {
        const ssize_t n = ::write(fd, bytes.data() + written, bytes.size() - written);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            ok = false;
            break;
        }
        written += static_cast<size_t>(n);
    }
    if (::close(fd) != 0) ok = false;
    return ok ? CreateResult::Ok : CreateResult::Error;
}
#endif

bool write_temp_audio(std::string_view bytes, const std::string& filename, ScopedFile& out_file) {
    std::error_code ec;
    const auto base = std::filesystem::temp_directory_path(ec);
    if (ec) return false;
    const std::string ext = allowed_temp_ext(filename);
    std::random_device rd;
    for (int attempt = 0; attempt < 16; attempt++) {
        const uint64_t token = (static_cast<uint64_t>(rd()) << 32) | rd();
        const std::string candidate = (base / ("tona-audio-" + std::to_string(token) + ext)).string();
        const CreateResult r = create_exclusive_file(candidate, bytes, out_file);
        if (r == CreateResult::Exists) continue;
        return r == CreateResult::Ok;
    }
    return false;
}

#ifndef _WIN32
void close_extra_fds(int max_fd) {
#if defined(__linux__) && defined(SYS_close_range)
    if (::syscall(SYS_close_range, 3U, ~0U, 0U) == 0) return;
#endif
    for (int fd = 3; fd < max_fd; fd++) ::close(fd);
}

void exec_ffmpeg_child(const std::string& bin, const std::string& input_path, int pipe_rd, int pipe_wr, int max_fd) {
    ::close(pipe_rd);
    if (::dup2(pipe_wr, STDOUT_FILENO) < 0) _exit(126);
    ::close(pipe_wr);
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg)
    const int devnull_in = ::open("/dev/null", O_RDONLY);
    if (devnull_in >= 0) {
        (void)::dup2(devnull_in, STDIN_FILENO);
        if (devnull_in > 2) ::close(devnull_in);
    }
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg)
    const int devnull_err = ::open("/dev/null", O_WRONLY);
    if (devnull_err >= 0) {
        (void)::dup2(devnull_err, STDERR_FILENO);
        if (devnull_err > 2) ::close(devnull_err);
    }
    close_extra_fds(max_fd);
    const char* argv[] = {bin.c_str(),
                          "-nostdin",
                          "-v",
                          "error",
                          "-protocol_whitelist",
                          "file,pipe",
                          "-format_whitelist",
                          "mp3,mov,m4a,ogg,flac,matroska,webm,aac,wav,aiff,caf",
                          "-i",
                          input_path.c_str(),
                          "-f",
                          "f32le",
                          "-acodec",
                          "pcm_f32le",
                          "-ac",
                          "1",
                          "-ar",
                          "16000",
                          "pipe:1",
                          nullptr};
    ::execvp(bin.c_str(), const_cast<char* const*>(argv));
    _exit(errno == ENOENT ? 127 : 126);
}

struct FloatAccumulator {
    std::vector<float>& out;
    uint8_t tail[sizeof(float)] = {};
    size_t tail_len = 0;
    size_t total_bytes = 0;

    bool append(const uint8_t* data, size_t n) {
        constexpr size_t kMaxBytes = kMaxDecodedSamples * sizeof(float);
        if (n > kMaxBytes - total_bytes) return false;
        total_bytes += n;
        size_t off = 0;
        if (tail_len > 0) {
            const size_t need = std::min(sizeof(float) - tail_len, n);
            std::memcpy(tail + tail_len, data, need);
            tail_len += need;
            off += need;
            if (tail_len == sizeof(float)) {
                float sample = 0.0f;
                std::memcpy(&sample, tail, sizeof(float));
                out.push_back(sample);
                tail_len = 0;
            }
        }
        const size_t full_floats = (n - off) / sizeof(float);
        if (full_floats > 0) {
            const size_t prev = out.size();
            out.resize(prev + full_floats);
            std::memcpy(out.data() + prev, data + off, full_floats * sizeof(float));
            off += full_floats * sizeof(float);
        }
        if (off < n) {
            tail_len = n - off;
            std::memcpy(tail, data + off, tail_len);
        }
        return true;
    }
};

void kill_and_reap(pid_t pid, int pipe_rd) {
    (void)::kill(pid, SIGKILL);
    ::close(pipe_rd);
    int st = 0;
    while (::waitpid(pid, &st, 0) < 0 && errno == EINTR) {
    }
}

bool read_ffmpeg_pipe(int pipe_rd, pid_t pid, std::vector<float>& out_pcm) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(kFfmpegTimeoutMs);
    FloatAccumulator acc{out_pcm};
    uint8_t buf[16384];
    for (;;) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            kill_and_reap(pid, pipe_rd);
            return false;
        }
        const int rem_ms =
            static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
        pollfd pfd{pipe_rd, POLLIN, 0};
        const int pr = ::poll(&pfd, 1, std::max(1, rem_ms));
        if (pr < 0 && errno == EINTR) continue;
        if (pr <= 0) {
            kill_and_reap(pid, pipe_rd);
            return false;
        }
        const ssize_t n = ::read(pipe_rd, buf, sizeof(buf));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        if (!acc.append(buf, static_cast<size_t>(n))) {
            kill_and_reap(pid, pipe_rd);
            return false;
        }
    }
    ::close(pipe_rd);
    return true;
}

// Spawns ffmpeg directly without a shell so filenames and environment paths cannot inject commands.
bool run_ffmpeg_posix(const std::string& bin, const std::string& input_path, std::vector<float>& out_pcm,
                      bool& not_found) {
    int pipefd[2];
    if (::pipe(pipefd) != 0) return false;
    (void)::fcntl(pipefd[0], F_SETFD, FD_CLOEXEC);
    (void)::fcntl(pipefd[1], F_SETFD, FD_CLOEXEC);
    const long open_max = ::sysconf(_SC_OPEN_MAX);
    const int max_fd = static_cast<int>(std::clamp<long>(open_max > 0 ? open_max : 1024, 3, 65536));
    const pid_t pid = ::fork();
    if (pid < 0) {
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        return false;
    }
    if (pid == 0) exec_ffmpeg_child(bin, input_path, pipefd[0], pipefd[1], max_fd);
    ::close(pipefd[1]);
    if (!read_ffmpeg_pipe(pipefd[0], pid, out_pcm)) return false;
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) return false;
    }
    if (WIFEXITED(status) && WEXITSTATUS(status) == 127) {
        not_found = true;
        return false;
    }
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}
#endif

}  // namespace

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
    ScopedFile tmp;
    if (!write_temp_audio(bytes, filename, tmp)) {
        res.error = {AudioErrorKind::InferenceFailed, "audio_temp_failed",
                     "Could not write temporary file for audio decoding"};
        return res;
    }
#ifdef _WIN32
    res.error = {AudioErrorKind::UnsupportedFormat, "unsupported_audio_format",
                 "Unsupported audio format. WAV files work built-in; convert MP3, M4A, OGG, FLAC, MP4, or MKV to "
                 "16 kHz WAV with ffmpeg before transcribing."};
    return res;
#else
    bool not_found = false;
    if (!run_ffmpeg_posix(bin, tmp.path, res.value, not_found)) {
        res.value.clear();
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
    if (res.value.empty()) {
        res.error = {AudioErrorKind::InvalidInput, "empty_audio", "Decoded audio contains no samples"};
        return res;
    }
    return res;
#endif
}

}  // namespace tona::audio
