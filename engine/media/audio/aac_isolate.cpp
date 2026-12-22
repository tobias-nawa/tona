// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "media/audio/aac_isolate.h"

#include <vector>

#ifdef __linux__
#include <fcntl.h>
#include <linux/audit.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <poll.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstring>
#endif

namespace tona::audio::isolate {

#ifndef __linux__

Outcome run(const std::function<int(const Emit&)>&, const Emit&, const Limits&) { return Outcome::Unavailable; }

#else

namespace {

constexpr int kExitCannotIsolate = 126;

#if defined(__x86_64__)
constexpr uint32_t kAudit = AUDIT_ARCH_X86_64;
#elif defined(__aarch64__)
constexpr uint32_t kAudit = AUDIT_ARCH_AARCH64;
#else
constexpr uint32_t kAudit = 0;
#endif

const std::vector<int>& allowed_syscalls() {
    static const std::vector<int> list = {
        SYS_read,
        SYS_write,
        SYS_close,
        SYS_mmap,
        SYS_munmap,
        SYS_mremap,
        SYS_mprotect,
        SYS_brk,
        SYS_madvise,
        SYS_futex,
        SYS_exit,
        SYS_exit_group,
        SYS_rt_sigreturn,
        SYS_rt_sigprocmask,
        SYS_clock_gettime,
        SYS_getrandom,
        SYS_sched_yield,
        SYS_restart_syscall,
        SYS_gettid,
        SYS_getpid,
#ifdef SYS_set_robust_list
        SYS_set_robust_list,
#endif
#ifdef SYS_rseq
        SYS_rseq,
#endif
    };
    return list;
}

bool install_seccomp() {
    if (kAudit == 0) return false;
    const auto& list = allowed_syscalls();
    std::vector<sock_filter> f;
    f.push_back(BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, arch)));
    f.push_back(BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, kAudit, 1, 0));
    f.push_back(BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS));
    f.push_back(BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, nr)));
    for (const int nr : list) {
        f.push_back(BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, static_cast<uint32_t>(nr), 0, 1));
        f.push_back(BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW));
    }
    f.push_back(BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS));
    sock_fprog prog{static_cast<unsigned short>(f.size()), f.data()};
    return prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) == 0 && prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &prog) == 0;
}

bool set_limits(const Limits& l) {
    const rlimit as{l.address_space_bytes, l.address_space_bytes};
    const rlimit cpu{l.cpu_seconds, l.cpu_seconds};
    const rlimit zero{0, 0};
    return setrlimit(RLIMIT_AS, &as) == 0 && setrlimit(RLIMIT_CPU, &cpu) == 0 && setrlimit(RLIMIT_CORE, &zero) == 0 &&
           setrlimit(RLIMIT_FSIZE, &zero) == 0 && setrlimit(RLIMIT_NPROC, &zero) == 0;
}

bool write_all(int fd, const void* p, size_t n) {
    const auto* b = static_cast<const char*>(p);
    while (n > 0) {
        const ssize_t w = ::write(fd, b, n);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) return false;
        b += w;
        n -= static_cast<size_t>(w);
    }
    return true;
}

struct Header {
    int32_t frames;    // 0 ends the stream
    int32_t channels;  // at the end: the child's status
    int32_t rate;
};

[[noreturn]] void child_main(int wfd, const std::function<int(const Emit&)>& child, const Limits& l) {
    // Resource limits first, then the filter; a failure of either means nothing is decoded.
    if (!set_limits(l) || !install_seccomp()) _exit(kExitCannotIsolate);
    const Emit emit = [wfd](const int16_t* pcm, int frames, int channels, int rate) {
        const Header h{frames, channels, rate};
        return write_all(wfd, &h, sizeof h) &&
               write_all(wfd, pcm, static_cast<size_t>(frames) * static_cast<size_t>(channels) * sizeof(int16_t));
    };
    const int status = child(emit);
    const Header end{0, status, 0};
    _exit(write_all(wfd, &end, sizeof end) ? 0 : 1);
}

enum class ReadResult { Done, Timeout, Closed };

ReadResult read_exact(int fd, void* p, size_t n, std::chrono::steady_clock::time_point deadline) {
    auto* b = static_cast<char*>(p);
    while (n > 0) {
        const auto left =
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
        if (left.count() <= 0) return ReadResult::Timeout;
        pollfd pf{fd, POLLIN, 0};
        const int pr = ::poll(&pf, 1, static_cast<int>(std::min<long long>(left.count(), 1000)));
        if (pr < 0 && errno == EINTR) continue;
        if (pr <= 0) continue;
        const ssize_t r = ::read(fd, b, n);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return ReadResult::Closed;
        b += r;
        n -= static_cast<size_t>(r);
    }
    return ReadResult::Done;
}

Outcome parent_read(int rfd, const Emit& on_frame, const Limits& l) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(l.wall_ms);
    std::vector<int16_t> buf(static_cast<size_t>(l.max_frames_per_record) * static_cast<size_t>(l.max_channels));
    for (;;) {
        Header h{};
        if (read_exact(rfd, &h, sizeof h, deadline) != ReadResult::Done) return Outcome::Damaged;
        if (h.frames == 0) return h.channels == 0 ? Outcome::Ok : Outcome::Damaged;
        if (h.frames < 0 || h.frames > l.max_frames_per_record || h.channels < 1 || h.channels > l.max_channels) {
            return Outcome::Damaged;
        }
        const size_t n = static_cast<size_t>(h.frames) * static_cast<size_t>(h.channels);
        if (read_exact(rfd, buf.data(), n * sizeof(int16_t), deadline) != ReadResult::Done) return Outcome::Damaged;
        if (!on_frame(buf.data(), h.frames, h.channels, h.rate)) return Outcome::Stopped;
    }
}

}  // namespace

Outcome run(const std::function<int(const Emit&)>& child, const Emit& on_frame, const Limits& limits) {
    int fds[2];
    if (::pipe2(fds, O_CLOEXEC) != 0) return Outcome::Unavailable;
    const pid_t pid = ::fork();
    if (pid < 0) {
        ::close(fds[0]);
        ::close(fds[1]);
        return Outcome::Unavailable;
    }
    if (pid == 0) {
        ::close(fds[0]);
        child_main(fds[1], child, limits);
    }
    ::close(fds[1]);
    Outcome out = parent_read(fds[0], on_frame, limits);
    ::close(fds[0]);
    if (out != Outcome::Ok) ::kill(pid, SIGKILL);
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
    if (WIFEXITED(status) && WEXITSTATUS(status) == kExitCannotIsolate) return Outcome::Unavailable;
    if (out == Outcome::Ok && !(WIFEXITED(status) && WEXITSTATUS(status) == 0)) return Outcome::Damaged;
    return out;
}

#endif

}  // namespace tona::audio::isolate
