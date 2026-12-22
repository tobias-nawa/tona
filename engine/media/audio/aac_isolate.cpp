// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "media/audio/aac_isolate.h"

#include "media/audio/aac_proto.h"
#include "media/audio/wav.h"

#ifdef __linux__
#include <dirent.h>
#include <fcntl.h>
#include <poll.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <cstring>
#endif

namespace tona::audio::isolate {

#ifndef __linux__

std::string default_helper() { return {}; }
Outcome run(const Job&, const Emit&, const Limits&) { return Outcome::Unavailable; }

#else

namespace {

namespace aac = tona::audio::aac;

constexpr size_t kInputChunk = 256U << 10;

// Descriptors the helper must not inherit: everything above stderr.
void add_close_actions(posix_spawn_file_actions_t* fa) {
#if defined(__GLIBC__) && defined(__GLIBC_PREREQ)
#if __GLIBC_PREREQ(2, 34)
    posix_spawn_file_actions_addclosefrom_np(fa, 3);
    return;
#endif
#endif
    std::vector<int> fds;
    if (DIR* d = ::opendir("/proc/self/fd")) {
        const int own = ::dirfd(d);
        while (const dirent* e = ::readdir(d)) {
            const int fd = static_cast<int>(std::strtol(e->d_name, nullptr, 10));
            if (fd > 2 && fd != own) fds.push_back(fd);
        }
        ::closedir(d);
    }
    for (const int fd : fds) posix_spawn_file_actions_addclose(fa, fd);
}

pid_t spawn_helper(const Job& job, int child_fd) {
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, child_fd, 0);
    posix_spawn_file_actions_adddup2(&fa, child_fd, 1);
    posix_spawn_file_actions_addopen(&fa, 2, "/dev/null", O_WRONLY, 0);
    add_close_actions(&fa);
    std::vector<std::string> args{job.helper};
    args.insert(args.end(), job.args.begin(), job.args.end());
    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
    for (std::string& a : args) argv.push_back(a.data());
    argv.push_back(nullptr);
    char lc[] = "LC_ALL=C";
    char* envp[] = {lc, nullptr};
    pid_t pid = -1;
    if (posix_spawn(&pid, job.helper.c_str(), &fa, nullptr, argv.data(), envp) != 0) pid = -1;
    posix_spawn_file_actions_destroy(&fa);
    return pid;
}

// Input side: the config, then units, as long as there is room in one chunk.
class Feeder {
public:
    explicit Feeder(const Job& job) : job_(job) {
        put32(static_cast<uint32_t>(job.asc.size()));
        buf_ += job.asc;
    }
    bool pending() const { return pos_ < buf_.size(); }
    const char* data() const { return buf_.data() + pos_; }
    size_t size() const { return buf_.size() - pos_; }
    void consumed(size_t n) { pos_ += n; }
    // Refills the buffer when it is empty; false once the end marker is queued and sent.
    void refill() {
        if (pending() || done_) return;
        buf_.clear();
        pos_ = 0;
        std::string unit;
        while (buf_.size() < kInputChunk) {
            if (!job_.next_unit(unit)) {
                put32(aac::kEndOfUnits);
                done_ = true;
                return;
            }
            put32(static_cast<uint32_t>(unit.size()));
            buf_ += unit;
        }
    }

private:
    void put32(uint32_t v) { buf_.append(reinterpret_cast<const char*>(&v), sizeof v); }
    const Job& job_;
    std::string buf_;
    size_t pos_ = 0;
    bool done_ = false;
};

// Output side: validates records and passes them on.
class Reader {
public:
    explicit Reader(const Emit& emit) : emit_(emit) {}
    void add(const char* p, size_t n) { buf_.append(p, n); }
    // Handles every complete record; returns Ok while more is expected.
    enum class State { More, Finished, Damaged, Stopped };
    State parse(bool& status_ok) {
        for (;;) {
            if (buf_.size() < sizeof(aac::FrameHeader)) return State::More;
            aac::FrameHeader h{};
            std::memcpy(&h, buf_.data(), sizeof h);
            if (h.frames == 0) {
                status_ok = h.channels == 0;
                return State::Finished;
            }
            // The helper is untrusted once it has seen hostile audio: every number is checked here again.
            if (h.frames < 0 || h.frames > aac::kMaxRecordFrames || h.channels < 1 ||
                h.channels > aac::kMaxRecordChannels || h.rate < kMinSampleRate || h.rate > kMaxSampleRate) {
                return State::Damaged;
            }
            const size_t bytes = static_cast<size_t>(h.frames) * static_cast<size_t>(h.channels) * sizeof(int16_t);
            if (buf_.size() < sizeof h + bytes) return State::More;
            std::vector<int16_t> pcm(bytes / sizeof(int16_t));
            std::memcpy(pcm.data(), buf_.data() + sizeof h, bytes);
            buf_.erase(0, sizeof h + bytes);
            if (!emit_(pcm.data(), h.frames, h.channels, h.rate)) return State::Stopped;
        }
    }

private:
    const Emit& emit_;
    std::string buf_;
};

constexpr int kExitGraceMs = 2000;  // time a helper gets to exit after its closing record

struct Pump {
    int fd;
    Feeder feeder;
    Reader reader;
    std::chrono::steady_clock::time_point deadline;
};

void send_some(Pump& p) {
    const ssize_t w = ::send(p.fd, p.feeder.data(), p.feeder.size(), MSG_NOSIGNAL | MSG_DONTWAIT);
    if (w > 0) p.feeder.consumed(static_cast<size_t>(w));
}

// Reads what the helper sent. Returns false when the exchange is over; `result` then holds the outcome.
bool receive_some(Pump& p, Outcome& result) {
    char buf[1 << 16];
    const ssize_t r = ::recv(p.fd, buf, sizeof buf, MSG_DONTWAIT);
    if (r < 0 && (errno == EAGAIN || errno == EINTR)) return true;
    if (r <= 0) {
        result = Outcome::Damaged;  // the helper ended before its closing record
        return false;
    }
    p.reader.add(buf, static_cast<size_t>(r));
    bool ok = false;
    switch (p.reader.parse(ok)) {
        case Reader::State::More:
            return true;
        case Reader::State::Finished:
            result = ok ? Outcome::Ok : Outcome::Damaged;
            return false;
        case Reader::State::Stopped:
            result = Outcome::Stopped;
            return false;
        case Reader::State::Damaged:
            break;
    }
    result = Outcome::Damaged;
    return false;
}

// One round of poll, send, and receive. Returns false when the exchange is over.
bool pump_once(Pump& p, Outcome& result) {
    p.feeder.refill();
    const auto left =
        std::chrono::duration_cast<std::chrono::milliseconds>(p.deadline - std::chrono::steady_clock::now());
    if (left.count() <= 0) {
        result = Outcome::Damaged;
        return false;
    }
    pollfd pf{p.fd, static_cast<short>(POLLIN | (p.feeder.pending() ? POLLOUT : 0)), 0};
    const int pr = ::poll(&pf, 1, static_cast<int>(std::min<long long>(left.count(), 1000)));
    if (pr < 0 && errno != EINTR) {
        result = Outcome::Damaged;
        return false;
    }
    if ((pf.revents & POLLOUT) != 0) send_some(p);
    if ((pf.revents & (POLLIN | POLLHUP | POLLERR)) == 0) return true;
    return receive_some(p, result);
}

Outcome exchange(int fd, const Job& job, const Emit& on_frame, const Limits& limits) {
    Pump p{fd, Feeder(job), Reader(on_frame),
           std::chrono::steady_clock::now() + std::chrono::milliseconds(limits.wall_ms)};
    Outcome result = Outcome::Damaged;
    while (pump_once(p, result)) {
    }
    return result;
}

}  // namespace

std::string default_helper() {
    char buf[4096];
    const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof buf - 1);
    if (n <= 0) return {};
    std::string dir(buf, static_cast<size_t>(n));
    const size_t slash = dir.rfind('/');
    if (slash == std::string::npos) return {};
    return dir.substr(0, slash) + "/tona";
}

bool usable_helper(const std::string& path) {
    struct stat st{};
    return !path.empty() && ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode) && (st.st_mode & S_IXUSR) != 0 &&
           (st.st_mode & S_IWOTH) == 0;
}

// The helper's exit status refines what the exchange saw.
Outcome with_exit_status(Outcome out, int status) {
    const bool exited = WIFEXITED(status);
    if (exited && WEXITSTATUS(status) == aac::kExitLibraryMissing) return Outcome::LibraryMissing;
    if (exited && WEXITSTATUS(status) == aac::kExitCannotIsolate) return Outcome::Unavailable;
    if (out == Outcome::Ok && !(exited && WEXITSTATUS(status) == 0)) return Outcome::Damaged;
    return out;
}

// Waits for the helper to end. After a clean closing record it gets a short grace time; a helper that is still there
// after that (or that ended the exchange badly) is killed. Returns false when it had to be killed after a good record.
bool reap(pid_t pid, bool graceful, int& status) {
    bool clean = true;
    if (graceful) {
        const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(kExitGraceMs);
        pid_t r = 0;
        while ((r = ::waitpid(pid, &status, WNOHANG)) == 0 && std::chrono::steady_clock::now() < until) {
            ::usleep(1000);
        }
        if (r == pid) return true;
        clean = false;
    }
    ::kill(pid, SIGKILL);
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
    return clean;
}

Outcome run(const Job& job, const Emit& on_frame, const Limits& limits) {
    if (!usable_helper(job.helper)) return Outcome::Unavailable;
    int sv[2];
    if (::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sv) != 0) return Outcome::Unavailable;
    const pid_t pid = spawn_helper(job, sv[1]);
    ::close(sv[1]);
    if (pid < 0) {
        ::close(sv[0]);
        return Outcome::Unavailable;
    }
    const Outcome out = exchange(sv[0], job, on_frame, limits);
    ::close(sv[0]);
    int status = 0;
    if (!reap(pid, out == Outcome::Ok, status)) return Outcome::Damaged;
    return with_exit_status(out, status);
}

#endif

}  // namespace tona::audio::isolate
