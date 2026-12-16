// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build probe && linux

package main

import (
	"os"
	"strconv"
	"syscall"
	"unsafe"
)

func init() {
	probes["fork"] = probeFork
	probes["mmap-exec"] = probeMmapExec
	probes["ptrace"] = func(string) error { return syscall.PtraceAttach(1) }
	probes["signal"] = probeSignal
	probes["tgkill"] = probeTgkill
	probes["prlimit"] = probePrlimit
	probes["newfstatat"] = probeNewfstatat
	probes["fcntl-sigio"] = probeFcntlSigio
}

func probeFork(string) error {
	_, err := syscall.ForkExec("/bin/true", []string{"true"}, &syscall.ProcAttr{})
	return err
}

func probeMmapExec(string) error {
	_, err := syscall.Mmap(-1, 0, 4096, syscall.PROT_READ|syscall.PROT_WRITE|syscall.PROT_EXEC, syscall.MAP_ANON|syscall.MAP_PRIVATE)
	return err
}

func probeSignal(pid string) error {
	n, _ := strconv.Atoi(pid)
	return syscall.Kill(n, syscall.SIGTERM)
}

func probeTgkill(pid string) error {
	n, _ := strconv.Atoi(pid)
	return syscall.Tgkill(n, n, syscall.SIGTERM)
}

func probePrlimit(target string) error {
	var pid uint64
	switch target {
	case "self":
		pid = uint64(os.Getpid())
	case "ppid":
		pid = uint64(os.Getppid())
	default:
		var err error
		pid, err = strconv.ParseUint(target, 10, 64)
		if err != nil {
			return err
		}
	}
	var rl syscall.Rlimit
	_, _, errno := syscall.Syscall6(
		syscall.SYS_PRLIMIT64,
		uintptr(pid),
		uintptr(syscall.RLIMIT_NOFILE),
		0,
		uintptr(unsafe.Pointer(&rl)),
		0,
		0,
	)
	if errno != 0 {
		return errno
	}
	return nil
}

func probeNewfstatat(path string) error {
	p, err := syscall.BytePtrFromString(path)
	if err != nil {
		return err
	}
	var st syscall.Stat_t
	// Linux ABI constants (fcntl.h): AT_FDCWD (-100) and AT_EMPTY_PATH (0x1000).
	atFDCWD := -100
	const atEmptyPath = 0x1000
	_, _, errno := syscall.Syscall6(
		sysNewfstatat,
		uintptr(atFDCWD),
		uintptr(unsafe.Pointer(p)),
		uintptr(unsafe.Pointer(&st)),
		atEmptyPath,
		0,
		0,
	)
	if errno != 0 {
		return errno
	}
	return nil
}

type fOwnerEx struct {
	ownerType int32
	pid       int32
}

func probeFcntlSigio(op string) error {
	var fds [2]int
	if err := syscall.Pipe2(fds[:], syscall.O_CLOEXEC); err != nil {
		return err
	}
	defer syscall.Close(fds[0])
	defer syscall.Close(fds[1])

	if op == "setown-ex" {
		// Linux ABI constant (fcntl.h): F_OWNER_PID = 1.
		owner := fOwnerEx{ownerType: 1, pid: int32(os.Getpid())}
		_, _, errno := syscall.Syscall(syscall.SYS_FCNTL, uintptr(fds[0]), syscall.F_SETOWN_EX, uintptr(unsafe.Pointer(&owner)))
		if errno != 0 {
			return errno
		}
		return nil
	}
	return runFcntlScalar(fds[0], op)
}

func runFcntlScalar(fd int, op string) error {
	const (
		fcntlCmdHi     = 0x100000000 | syscall.F_GETFL
		flagsNonbAsync = syscall.O_NONBLOCK | syscall.O_ASYNC
	)
	ops := map[string][2]uintptr{
		"setown":               {syscall.F_SETOWN, uintptr(os.Getpid())},
		"setsig":               {syscall.F_SETSIG, uintptr(syscall.SIGKILL)},
		"setfl-async":          {syscall.F_SETFL, syscall.O_ASYNC},
		"setfl-nonblock-async": {syscall.F_SETFL, flagsNonbAsync},
		"cmd-hi":               {fcntlCmdHi, 0},
		"setfl-nonblock":       {syscall.F_SETFL, syscall.O_NONBLOCK},
		"getfl":                {syscall.F_GETFL, 0},
		"getfd":                {syscall.F_GETFD, 0},
		"setfd":                {syscall.F_SETFD, syscall.FD_CLOEXEC},
		"dupfd-cloexec":        {syscall.F_DUPFD_CLOEXEC, 3},
	}
	pair, ok := ops[op]
	if !ok {
		return syscall.EINVAL
	}
	r1, _, errno := syscall.Syscall(syscall.SYS_FCNTL, uintptr(fd), pair[0], pair[1])
	if errno != 0 {
		return errno
	}
	if op == "dupfd-cloexec" {
		_ = syscall.Close(int(r1))
	}
	return nil
}
