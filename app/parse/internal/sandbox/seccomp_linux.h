// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The seccomp filter of tona-parse (included by sandbox_linux.c). Every syscall is looked up in these lists; a call
// in none of them ends the process (SECCOMP_RET_KILL_PROCESS). The lists come from `strace -f` runs of tona-parse on
// every document kind plus the Go runtime's needs; keep them as short as the tests allow.

#ifdef __x86_64__
#define TONA_AUDIT_ARCH AUDIT_ARCH_X86_64
#elif defined(__aarch64__)
#define TONA_AUDIT_ARCH AUDIT_ARCH_AARCH64
#else
#error "tona-parse sandbox: unsupported CPU"
#endif

static const int allowed[] = {
    __NR_read,         __NR_write,          __NR_close,           __NR_lseek,
    __NR_pread64,      __NR_readv,          __NR_writev,          __NR_fstat,
    __NR_brk,          __NR_munmap,         __NR_mremap,          __NR_madvise,
    __NR_rt_sigaction, __NR_rt_sigprocmask, __NR_rt_sigreturn,    __NR_sigaltstack,
    __NR_futex,        __NR_nanosleep,      __NR_clock_nanosleep, __NR_clock_gettime,
    __NR_clock_getres, __NR_gettimeofday,   __NR_sched_yield,     __NR_sched_getaffinity,
    __NR_gettid,       __NR_getpid,         __NR_set_tid_address, __NR_set_robust_list,
    __NR_rseq,         __NR_getrandom,      __NR_epoll_create1,   __NR_epoll_ctl,
    __NR_epoll_pwait,  __NR_eventfd2,       __NR_pipe2,           __NR_getrlimit,
    __NR_getrusage,    __NR_uname,          __NR_sysinfo,         __NR_getuid,
    __NR_geteuid,      __NR_getgid,         __NR_getegid,         __NR_exit,
    __NR_exit_group,
#ifdef __NR_arch_prctl
    __NR_arch_prctl,
#endif
#ifdef __NR_epoll_wait
    __NR_epoll_wait,
#endif
#ifdef __NR_time
    __NR_time,
#endif
};

// Failing is the right answer for these: libraries try them at start and have a fallback.
static const int denied[] = {
    __NR_openat, __NR_openat2, __NR_readlinkat, __NR_getdents64, __NR_faccessat, __NR_faccessat2,
    __NR_statx,  __NR_getcwd,  __NR_ioctl,
#ifdef __NR_open
    __NR_open,   __NR_stat,    __NR_lstat,      __NR_access,     __NR_readlink,  __NR_getdents,
#endif
};

#define MAX_INSNS 256
#define PROT_EXEC_BIT 4
// Namespace flags of clone: a thread never needs them.
#define CLONE_NEW_ANY 0x7e020000U
#define CLONE_THREAD_BIT 0x00010000U
#define PRCTL_SET_VMA 0x53564d41
#define PRCTL_SET_NAME 15
#define PRCTL_GET_NAME 16
#define X32_BIT 0x40000000U

enum label {
    L_NEXT = 0,
    L_ALLOW,
    L_EPERM,
    L_ENOSYS,
    L_KILL,
    L_MM,
    L_CLONE,
    L_PRCTL,
    L_TGKILL,
    L_PRLIMIT,
    L_FCNTL,
    L_FCNTL_SETFL,
    L_COUNT,
};

struct prog {
    struct sock_filter insn[MAX_INSNS];
    int n;
    int jt[MAX_INSNS], jf[MAX_INSNS];  // labels of jump targets, resolved in finish()
    int pos[L_COUNT];
};

static void emit(struct prog* p, struct sock_filter f, int jt, int jf) {
    if (p->n >= MAX_INSNS) die("tona-parse: sandbox: filter too long\n");
    p->insn[p->n] = f;
    p->jt[p->n] = jt;
    p->jf[p->n] = jf;
    p->n++;
}

#define LOAD(off) (struct sock_filter) BPF_STMT(BPF_LD | BPF_W | BPF_ABS, (off))
#define JEQ(k) (struct sock_filter) BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, (k), 0, 0)
#define JSET(k) (struct sock_filter) BPF_JUMP(BPF_JMP | BPF_JSET | BPF_K, (k), 0, 0)
#define JGE(k) (struct sock_filter) BPF_JUMP(BPF_JMP | BPF_JGE | BPF_K, (k), 0, 0)
#define RET(v) (struct sock_filter) BPF_STMT(BPF_RET | BPF_K, (v))
#define ARG(i) (offsetof(struct seccomp_data, args[i]))
// Both supported targets (x86_64 and aarch64) are little-endian.
#define ARG_LO(i) ARG(i)
#define ARG_HI(i) (ARG(i) + 4)
#define NR offsetof(struct seccomp_data, nr)

// finish turns the labels into relative jump offsets.
static void finish(struct prog* p) {
    for (int i = 0; i < p->n; i++) {
        if (BPF_CLASS(p->insn[i].code) != BPF_JMP) continue;
        int t = p->jt[i] ? p->pos[p->jt[i]] - (i + 1) : 0;
        int f = p->jf[i] ? p->pos[p->jf[i]] - (i + 1) : 0;
        if (t < 0 || t > 255 || f < 0 || f > 255) die("tona-parse: sandbox: filter jump too far\n");
        p->insn[i].jt = (uint8_t)t;
        p->insn[i].jf = (uint8_t)f;
    }
}

static void build(struct prog* p, int self) {
    emit(p, LOAD(offsetof(struct seccomp_data, arch)), 0, 0);
    emit(p, JEQ(TONA_AUDIT_ARCH), L_NEXT, L_KILL);
    emit(p, LOAD(NR), 0, 0);
#ifdef __x86_64__
    emit(p, JGE(X32_BIT), L_KILL, L_NEXT);  // the x32 system call table is a second way in
#endif
    for (size_t i = 0; i < sizeof allowed / sizeof *allowed; i++) emit(p, JEQ(allowed[i]), L_ALLOW, L_NEXT);
    for (size_t i = 0; i < sizeof denied / sizeof *denied; i++) emit(p, JEQ(denied[i]), L_EPERM, L_NEXT);
    emit(p, JEQ(__NR_mmap), L_MM, L_NEXT);
    emit(p, JEQ(__NR_mprotect), L_MM, L_NEXT);
    // Reject newfstatat with ENOSYS so glibc falls back to fstat (in allowed[]); allowing AT_EMPTY_PATH
    // would still permit path resolution when the caller supplies a non-empty pathname pointer.
    emit(p, JEQ(__NR_newfstatat), L_ENOSYS, L_NEXT);
    emit(p, JEQ(__NR_clone), L_CLONE, L_NEXT);
    emit(p, JEQ(__NR_prctl), L_PRCTL, L_NEXT);
    emit(p, JEQ(__NR_tgkill), L_TGKILL, L_NEXT);
    emit(p, JEQ(__NR_prlimit64), L_PRLIMIT, L_NEXT);
    emit(p, JEQ(__NR_fcntl), L_FCNTL, L_NEXT);
    emit(p, JEQ(__NR_clone3), L_ENOSYS, L_NEXT);  // glibc falls back to clone, whose flags can be checked
    emit(p, RET(SECCOMP_RET_KILL_PROCESS), 0, 0);

    p->pos[L_MM] = p->n;  // no executable mappings: neither PDFium nor Go need one after start
    emit(p, LOAD(ARG(2)), 0, 0);
    emit(p, JSET(PROT_EXEC_BIT), L_EPERM, L_ALLOW);
    p->pos[L_CLONE] = p->n;  // threads yes, processes and namespaces no
    emit(p, LOAD(ARG(0)), 0, 0);
    emit(p, JSET(CLONE_NEW_ANY), L_EPERM, L_NEXT);
    emit(p, JSET(CLONE_THREAD_BIT), L_ALLOW, L_EPERM);
    p->pos[L_PRCTL] = p->n;  // the Go runtime names its memory; nothing else
    emit(p, LOAD(ARG(0)), 0, 0);
    emit(p, JEQ(PRCTL_SET_VMA), L_ALLOW, L_NEXT);
    emit(p, JEQ(PRCTL_SET_NAME), L_ALLOW, L_NEXT);
    emit(p, JEQ(PRCTL_GET_NAME), L_ALLOW, L_EPERM);
    p->pos[L_TGKILL] = p->n;  // the Go runtime signals its own threads to preempt them; no other process
    emit(p, LOAD(ARG(0)), 0, 0);
    emit(p, JEQ((uint32_t)self), L_ALLOW, L_EPERM);
    p->pos[L_PRLIMIT] = p->n;  // query or lower own limits (pid 0 or self); never another process
    emit(p, LOAD(ARG_HI(0)), 0, 0);
    emit(p, JEQ(0), L_NEXT, L_EPERM);
    emit(p, LOAD(ARG_LO(0)), 0, 0);
    emit(p, JEQ(0), L_ALLOW, L_NEXT);
    emit(p, JEQ((uint32_t)self), L_ALLOW, L_EPERM);
    p->pos[L_FCNTL] = p->n;  // basic fd/status flags only; block F_SETOWN/F_SETSIG/O_ASYNC signal delivery
    emit(p, LOAD(ARG_HI(1)), 0, 0);
    emit(p, JEQ(0), L_NEXT, L_EPERM);
    emit(p, LOAD(ARG_LO(1)), 0, 0);
    emit(p, JEQ(F_GETFD), L_ALLOW, L_NEXT);
    emit(p, JEQ(F_SETFD), L_ALLOW, L_NEXT);
    emit(p, JEQ(F_GETFL), L_ALLOW, L_NEXT);
    emit(p, JEQ(F_DUPFD), L_ALLOW, L_NEXT);
    emit(p, JEQ(F_DUPFD_CLOEXEC), L_ALLOW, L_NEXT);
    emit(p, JEQ(F_SETFL), L_FCNTL_SETFL, L_EPERM);
    p->pos[L_FCNTL_SETFL] = p->n;
    emit(p, LOAD(ARG_LO(2)), 0, 0);
    emit(p, JSET(O_ASYNC), L_EPERM, L_ALLOW);
    p->pos[L_ALLOW] = p->n;
    emit(p, RET(SECCOMP_RET_ALLOW), 0, 0);
    p->pos[L_EPERM] = p->n;
    emit(p, RET(SECCOMP_RET_ERRNO | EPERM), 0, 0);
    p->pos[L_ENOSYS] = p->n;
    emit(p, RET(SECCOMP_RET_ERRNO | ENOSYS), 0, 0);
    p->pos[L_KILL] = p->n;
    emit(p, RET(SECCOMP_RET_KILL_PROCESS), 0, 0);
    finish(p);
}

static void install_seccomp(void) {
    static struct prog p;
    build(&p, getpid());
    struct sock_fprog fprog = {(unsigned short)p.n, p.insn};
    if (prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &fprog) != 0) die("tona-parse: sandbox: seccomp failed\n");
}
