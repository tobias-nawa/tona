// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "media/audio/aac_helper.h"

#include <cstring>
#include <string>
#include <vector>

#include "media/audio/aac_lib.h"
#include "media/audio/aac_proto.h"

#ifdef __linux__
#include <linux/audit.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cerrno>
#include <cstddef>
#endif

namespace tona::audio::aac {

#ifdef __linux__

namespace {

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
        SYS_munmap,
        SYS_mremap,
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

bool read_all(void* p, size_t n) {
    auto* b = static_cast<char*>(p);
    while (n > 0) {
        const ssize_t r = ::read(STDIN_FILENO, b, n);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        b += r;
        n -= static_cast<size_t>(r);
    }
    return true;
}

bool write_all(const void* p, size_t n) {
    const auto* b = static_cast<const char*>(p);
    while (n > 0) {
        const ssize_t w = ::write(STDOUT_FILENO, b, n);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) return false;
        b += w;
        n -= static_cast<size_t>(w);
    }
    return true;
}

struct Options {
    bool probe = false;
    bool require_root = true;
    std::vector<std::string> dirs;
};

bool parse_args(int argc, char** argv, bool test_options, Options& o) {
    for (int i = 2; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--probe") {
            o.probe = true;
        } else if (test_options && a == "--any-owner") {
            o.require_root = false;
        } else if (test_options && a == "--lib-dir" && i + 1 < argc) {
            o.dirs.emplace_back(argv[++i]);
        } else {
            return false;
        }
    }
    return true;
}

// Reads the asc and then the units from stdin; the access units are read one at a time.
bool read_asc(std::string& asc) {
    uint32_t n = 0;
    if (!read_all(&n, sizeof n) || n == 0 || n > kMaxAscBytes) return false;
    asc.resize(n);
    return read_all(asc.data(), n);
}

bool next_unit(std::string& unit) {
    uint32_t n = 0;
    if (!read_all(&n, sizeof n) || n == kEndOfUnits) return false;
    if (n > kMaxUnitBytes) _exit(kExitBadInput);
    unit.resize(n);
    if (n > 0 && !read_all(unit.data(), n)) _exit(kExitBadInput);
    return true;
}

bool emit_block(const int16_t* pcm, int frames, int channels, int rate) {
    const FrameHeader h{frames, channels, rate};
    return write_all(&h, sizeof h) &&
           write_all(pcm, static_cast<size_t>(frames) * static_cast<size_t>(channels) * sizeof(int16_t));
}

}  // namespace

bool apply_process_limits(const SandboxLimits& l) {
    const rlimit as{l.address_space_bytes, l.address_space_bytes};
    const rlimit cpu{l.cpu_seconds, l.cpu_seconds};
    const rlimit zero{0, 0};
    return prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) == 0 && setrlimit(RLIMIT_AS, &as) == 0 &&
           setrlimit(RLIMIT_CPU, &cpu) == 0 && setrlimit(RLIMIT_CORE, &zero) == 0 &&
           setrlimit(RLIMIT_FSIZE, &zero) == 0 && setrlimit(RLIMIT_NPROC, &zero) == 0;
}

bool install_syscall_filter() {
    if (kAudit == 0) return false;
    std::vector<sock_filter> f;
    f.push_back(BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, arch)));
    f.push_back(BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, kAudit, 1, 0));
    f.push_back(BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS));
    f.push_back(BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, nr)));
    // The library is loaded before the filter: nothing may map or make memory executable afterward. Argument 2 of
    // mmap and mprotect is the protection; its low 32 bits are the C int.
    for (const int nr : {SYS_mmap, SYS_mprotect}) {
        f.push_back(BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, static_cast<uint32_t>(nr), 0, 4));
        f.push_back(BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, args) + 2 * sizeof(uint64_t)));
        f.push_back(BPF_JUMP(BPF_JMP | BPF_JSET | BPF_K, PROT_EXEC, 1, 0));
        f.push_back(BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW));
        f.push_back(BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS));
        f.push_back(BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, nr)));
    }
    for (const int nr : allowed_syscalls()) {
        f.push_back(BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, static_cast<uint32_t>(nr), 0, 1));
        f.push_back(BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW));
    }
    f.push_back(BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS));
    sock_fprog prog{static_cast<unsigned short>(f.size()), f.data()};
    return prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &prog) == 0;
}

int aac_helper_main(int argc, char** argv, bool test_options) {
    Options opt;
    if (!parse_args(argc, argv, test_options, opt)) return kExitBadInput;
    // Order matters: limits first, the library is opened while files are still reachable, the filter comes last.
    if (!apply_process_limits({})) return kExitCannotIsolate;
    Api api;
    if (!open_library(opt.dirs, opt.require_root, api)) return kExitLibraryMissing;
    if (!install_syscall_filter()) return kExitCannotIsolate;
    if (opt.probe) {  // a positive answer: the library is loaded and the filter is on
        const FrameHeader end{0, 0, 0};
        return write_all(&end, sizeof end) ? kExitOk : kExitBadInput;
    }
    std::string asc;
    if (!read_asc(asc)) return kExitBadInput;
    const Loop r = run_decoder(api, asc, next_unit, emit_block);
    const FrameHeader end{0, r == Loop::Ok ? 0 : 1, 0};
    return write_all(&end, sizeof end) ? kExitOk : kExitBadInput;
}

#elif !defined(_WIN32)

bool apply_process_limits(const SandboxLimits&) { return false; }
bool install_syscall_filter() { return false; }
int aac_helper_main(int, char**, bool) { return kExitCannotIsolate; }

#endif

}  // namespace tona::audio::aac
