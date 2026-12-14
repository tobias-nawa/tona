// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build darwin && cgo

// Package sandbox applies macOS process confinement for tona-parse before any untrusted document bytes are read:
//   - closes all inherited file descriptors above stderr (2);
//   - enforces POSIX setrlimit caps on CPU time (50/55 s), file writes (0), core dumps (0), and open descriptors
//     (at most 64);
//   - enforces the Go heap memory ceiling via runtime/debug.SetMemoryLimit (macOS arm64 XNU returns EINVAL for
//     setrlimit on RLIMIT_DATA and RLIMIT_AS because of Mach VM and dyld shared cache reservations);
//   - clears all inherited environment variables;
//   - applies a deny-default Seatbelt profile via sandbox_init that blocks filesystem reads outside system libraries,
//     all filesystem writes, all network access, and child process creation.
package sandbox

/*
extern int tona_apply_seatbelt(const char *profile, char **errbuf);
extern void tona_free_seatbelt_error(char *errbuf);
extern void tona_free_cstring(char *p);
*/
import "C"

import (
	"errors"
	"fmt"
	"os"
	"runtime/debug"
	"sync"
	"syscall"
)

// Deny-default Seatbelt profile allowing only self-signaling/pidinfo, sysctl reads, system logger, and read-only
// access to Apple system library paths and /dev/{null,urandom,random}. All user paths, writes, network, and exec
// are denied by default.
const seatbeltProfile = `(version 1)
(deny default)
(allow signal (target self))
(allow process-info-pidinfo (target self))
(allow mach-lookup (global-name "com.apple.system.logger"))
(allow sysctl-read)
(allow file-read-data file-read-metadata
	(subpath "/usr/lib")
	(subpath "/System/Library")
	(subpath "/Library/Apple")
	(literal "/dev/null")
	(literal "/dev/urandom")
	(literal "/dev/random"))
`

var (
	applyOnce sync.Once
	status    = "none"
)

// Apply closes extra descriptors, enforces macOS resource limits, clears the environment, and activates Seatbelt.
// Any failure terminates the process with exit code 3 before untrusted input is read.
func Apply() {
	applyOnce.Do(func() {
		closeExtraFDs()
		limits := []struct {
			resource int
			soft     uint64
			hard     uint64
		}{
			{syscall.RLIMIT_CORE, 0, 0},
			{syscall.RLIMIT_FSIZE, 0, 0},
			{syscall.RLIMIT_CPU, limitCPUSoft, limitCPUHard},
			{syscall.RLIMIT_NOFILE, limitNoFile, limitNoFile},
		}
		for _, lim := range limits {
			if err := setClampedLimit(lim.resource, lim.soft, lim.hard); err != nil {
				fmt.Fprintf(os.Stderr, "tona-parse: sandbox: setrlimit(%d) failed: %v\n", lim.resource, err)
				os.Exit(exitSandbox)
			}
		}
		debug.SetMemoryLimit(limitData)
		os.Clearenv()
		if err := applySeatbelt(); err != nil {
			fmt.Fprintf(os.Stderr, "tona-parse: sandbox: seatbelt failed: %v\n", err)
			os.Exit(exitSandbox)
		}
		status = "seatbelt+rlimit+stdio"
	})
}

func applySeatbelt() error {
	cProfile := C.CString(seatbeltProfile)
	defer C.tona_free_cstring(cProfile)
	var cErr *C.char
	rc := C.tona_apply_seatbelt(cProfile, &cErr)
	defer C.tona_free_seatbelt_error(cErr)
	if rc != 0 {
		if cErr != nil {
			return errors.New(C.GoString(cErr))
		}
		return fmt.Errorf("sandbox_init returned %d", int(rc))
	}
	return nil
}

// Active reports whether macOS restrictions are active.
func Active() bool { return status != "" && status != "none" }

// Status names the active macOS restrictions.
func Status() string { return status }
