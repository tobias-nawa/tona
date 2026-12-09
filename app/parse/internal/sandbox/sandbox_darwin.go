// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build darwin

// Package sandbox applies macOS process restrictions for tona-parse before any untrusted document bytes are read:
//   - enforces POSIX setrlimit caps on data, virtual address space, CPU time, file writes (0), core dumps (0),
//     and open file descriptors;
//   - clears all inherited environment variables.
//
// Seatbelt sandbox_init is intentionally not used because Apple deprecated the public API (macos 10.8) and
// PDFium links AppKit/CoreGraphics frameworks; strict stdio-only CLI confinement, rlimits, and the parent
// process watchdog enforce isolation without breaking codesign or notarization.
package sandbox

import (
	"fmt"
	"os"
	"sync"
	"syscall"
)

const (
	// Resource caps match sandbox_linux.c: 2 GiB data cap, 16 GiB address-space roof, 50/55 s CPU backstop,
	// 0-byte file writes and core dumps, and at most 64 open file descriptors.
	limitData    uint64 = 2 << 30
	limitAS      uint64 = 16 << 30
	limitCPUSoft uint64 = 50
	limitCPUHard uint64 = 55
	limitNoFile  uint64 = 64
	exitSandbox         = 3
)

var (
	applyOnce sync.Once
	status    = "none"
)

// Apply enforces macOS resource limits and clears the environment.
// Any failure terminates the process with exit code 3 before untrusted input is read.
func Apply() {
	applyOnce.Do(func() {
		limits := []struct {
			resource int
			soft     uint64
			hard     uint64
		}{
			{syscall.RLIMIT_CORE, 0, 0},
			{syscall.RLIMIT_FSIZE, 0, 0},
			{syscall.RLIMIT_CPU, limitCPUSoft, limitCPUHard},
			{syscall.RLIMIT_DATA, limitData, limitData},
			{syscall.RLIMIT_AS, limitAS, limitAS},
			{syscall.RLIMIT_NOFILE, limitNoFile, limitNoFile},
		}
		for _, lim := range limits {
			if err := setClampedLimit(lim.resource, lim.soft, lim.hard); err != nil {
				fmt.Fprintf(os.Stderr, "tona-parse: sandbox: setrlimit(%d) failed: %v\n", lim.resource, err)
				os.Exit(exitSandbox)
			}
		}
		os.Clearenv()
		status = "rlimit+stdio"
	})
}

func setClampedLimit(resource int, soft, hard uint64) error {
	var cur syscall.Rlimit
	if err := syscall.Getrlimit(resource, &cur); err != nil {
		return err
	}
	next := clampRlimit(cur, soft, hard)
	return syscall.Setrlimit(resource, &next)
}

func clampRlimit(cur syscall.Rlimit, soft, hard uint64) syscall.Rlimit {
	// Never attempt to raise a hard limit above what the parent already enforced (macOS returns EINVAL/EPERM).
	if hard > cur.Max {
		hard = cur.Max
	}
	if soft > hard {
		soft = hard
	}
	return syscall.Rlimit{Cur: soft, Max: hard}
}

// Active reports whether macOS restrictions are active.
func Active() bool { return status != "" && status != "none" }

// Status names the active macOS restrictions.
func Status() string { return status }
