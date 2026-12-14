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
