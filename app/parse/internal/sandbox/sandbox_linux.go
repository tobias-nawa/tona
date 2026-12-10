// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build linux && cgo

// Package sandbox is the restriction tona-parse puts on itself on Linux. The work is done in C, in a constructor that
// the dynamic loader runs before main and before the Go runtime starts a second thread, so every thread of the
// process inherits it and nothing has run yet that a file could have influenced:
//
//   - no_new_privs, no core dump, not dumpable (no ptrace or /proc reads by other programs of the same user);
//   - every file descriptor above 2 closed;
//   - resource limits: address space, CPU time, no file writes, few descriptors;
//   - Landlock: no file system access at all and no TCP connect or bind (when the kernel has Landlock);
//   - seccomp: an allow-list of system calls. Opening and listing files, which libraries try at start, fail with
//     EPERM; mapping memory as executable fails; threads may be created, processes may not; everything else (sockets,
//     exec, ptrace, mount, ...) kills the process.
//
// The file arrives on standard input and the result leaves on standard output; the process needs nothing else.
package sandbox

/*
extern const char *tona_sandbox_status(void);
*/
import "C"

// Apply is a no-op on Linux because the C constructor already installed Landlock, seccomp, and resource limits
// before main started.
func Apply() {}

// Active reports whether the restrictions are in place. The constructor ends the process when it cannot set up the
// parts it requires (seccomp, no_new_privs, limits), so Active is true whenever this code runs.
func Active() bool { return Status() != "" && Status() != "none" }

// Status names the active restrictions, for example "landlock+seccomp+rlimit".
func Status() string { return C.GoString(C.tona_sandbox_status()) }
