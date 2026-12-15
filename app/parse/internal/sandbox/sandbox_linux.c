// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The sandbox of tona-parse; see sandbox_linux.go for what it does and why it runs in a constructor.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/audit.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <sched.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>

// Limits of one parser process. DATA is the real memory cap: it counts what the process writes (heap, thread stacks,
// anonymous mappings), not the address space the Go runtime and glibc reserve per thread without using it (about
// 70 MiB per thread; RLIMIT_AS at 2 GiB killed a parse that needed 100 MiB). AS is only a roof against absurd
// reservations. CPU: the process watchdog stops at 60 s wall clock; this is the backstop.
#define LIMIT_DATA (2ULL << 30)
#define LIMIT_AS (16ULL << 30)
#define LIMIT_CPU_SOFT 50
#define LIMIT_CPU_HARD 55
#define LIMIT_NOFILE 64

// Landlock constants are repeated here: the build machine's kernel headers may be older than the running kernel.
#define LL_CREATE_RULESET 444
#define LL_RESTRICT_SELF 446
#define LL_VERSION_FLAG (1U << 0)
#define LL_FS_ALL_V1 0x1fffULL
#define LL_FS_REFER (1ULL << 13)
#define LL_FS_TRUNCATE (1ULL << 14)
#define LL_FS_IOCTL_DEV (1ULL << 15)
#define LL_FS_RESOLVE_UNIX (1ULL << 16)
#define LL_NET_TCP 0x3ULL
#define LL_NET_UDP 0xcULL
#define LL_SCOPE_ALL 0x3ULL

struct ll_attr {
    uint64_t fs, net, scoped;
};

static const char *status = "none";

const char *tona_sandbox_status(void) { return status; }

static void die(const char *msg) {
    size_t n = strlen(msg);
    if (write(2, msg, n) < 0) {
        // nothing left to report to
    }
    _exit(3);
}

static void set_limit(int resource, rlim_t soft, rlim_t hard) {
    struct rlimit cur;
    if (getrlimit(resource, &cur) != 0) die("tona-parse: sandbox: getrlimit failed\n");
    // Never attempt to raise a hard limit above what the parent already enforced (returns EPERM unprivileged).
    if (cur.rlim_max != RLIM_INFINITY && (hard == RLIM_INFINITY || hard > cur.rlim_max)) {
        hard = cur.rlim_max;
    }
    if (hard != RLIM_INFINITY && (soft == RLIM_INFINITY || soft > hard)) {
        soft = hard;
    }
    struct rlimit rl = {soft, hard};
    if (setrlimit(resource, &rl) != 0) die("tona-parse: sandbox: setrlimit failed\n");
}

static void limits(void) {
    set_limit(RLIMIT_AS, LIMIT_AS, LIMIT_AS);
    set_limit(RLIMIT_DATA, LIMIT_DATA, LIMIT_DATA);
    set_limit(RLIMIT_CPU, LIMIT_CPU_SOFT, LIMIT_CPU_HARD);
    set_limit(RLIMIT_FSIZE, 0, 0);
    set_limit(RLIMIT_CORE, 0, 0);
    set_limit(RLIMIT_MEMLOCK, 0, 0);
    set_limit(RLIMIT_NOFILE, LIMIT_NOFILE, LIMIT_NOFILE);
}

// landlock denies all file system access and TCP/UDP bind and connect that the kernel's ABI can express. It returns
// 1 when it is on and 0 when the kernel has no Landlock (seccomp below still blocks files and sockets).
static int landlock(void) {
    long abi = syscall(LL_CREATE_RULESET, NULL, 0, LL_VERSION_FLAG);
    if (abi < 1) return 0;
    struct ll_attr attr = {LL_FS_ALL_V1, 0, 0};
    size_t size = sizeof(uint64_t);
    if (abi >= 2) attr.fs |= LL_FS_REFER;
    if (abi >= 3) attr.fs |= LL_FS_TRUNCATE;
    if (abi >= 4) {
        attr.net = LL_NET_TCP;
        size = 2 * sizeof(uint64_t);
    }
    if (abi >= 5) attr.fs |= LL_FS_IOCTL_DEV;
    if (abi >= 6) {
        attr.scoped = LL_SCOPE_ALL;
        size = 3 * sizeof(uint64_t);
    }
    if (abi >= 9) attr.fs |= LL_FS_RESOLVE_UNIX;
    if (abi >= 10) attr.net |= LL_NET_UDP;
    int fd = (int)syscall(LL_CREATE_RULESET, &attr, size, 0);
    if (fd < 0) die("tona-parse: sandbox: landlock_create_ruleset failed\n");
    if (syscall(LL_RESTRICT_SELF, fd, 0) != 0) die("tona-parse: sandbox: landlock_restrict_self failed\n");
    close(fd);
    return 1;
}

#include "seccomp_linux.h"

__attribute__((constructor)) static void tona_sandbox(void) {
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0) die("tona-parse: sandbox: no_new_privs failed\n");
    prctl(PR_SET_DUMPABLE, 0, 0, 0, 0);
#ifdef __NR_close_range
    syscall(__NR_close_range, 3U, ~0U, 0U);
#endif
    limits();
    int ll = landlock();
    install_seccomp();
    status = ll ? "landlock+seccomp+rlimit" : "seccomp+rlimit";
}
