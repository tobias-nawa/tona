// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build darwin

package sandbox

import (
	"os"
	"strconv"
	"syscall"
)

const (
	// Resource caps match sandbox_linux.c: 2 GiB memory ceiling, 50/55 s CPU backstop, 0-byte file writes and core
	// dumps, and at most 64 open file descriptors.
	limitData    int64  = 2 << 30
	limitCPUSoft uint64 = 50
	limitCPUHard uint64 = 55
	limitNoFile  uint64 = 64
	exitSandbox         = 3
)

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

// closeExtraFDs closes all inherited file descriptors above stderr (2) before Seatbelt denies /dev/fd.
func closeExtraFDs() {
	if closeFDsFromDevFD() {
		return
	}
	var lim syscall.Rlimit
	hi := 1024
	if syscall.Getrlimit(syscall.RLIMIT_NOFILE, &lim) == nil && lim.Cur > 0 && lim.Cur < 4096 {
		hi = int(lim.Cur)
	}
	for fd := 3; fd < hi; fd++ {
		_ = syscall.Close(fd)
	}
}

func closeFDsFromDevFD() bool {
	dir, err := os.Open("/dev/fd")
	if err != nil {
		return false
	}
	dirFD := int(dir.Fd())
	names, err := dir.Readdirnames(-1)
	_ = dir.Close()
	if err != nil {
		return false
	}
	for _, name := range names {
		fd, convErr := strconv.Atoi(name)
		if convErr == nil && fd > 2 && fd != dirFD {
			_ = syscall.Close(fd)
		}
	}
	return true
}
