// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build probe && linux

package main

import (
	"fmt"
	"net"
	"os"
	"os/exec"
	"strconv"
	"syscall"
	"time"
	"unsafe"
)

// The test build adds `tona-parse --kind x PROBE ARG`: after the sandbox is on, it tries one thing a hostile file
// might, and prints ALLOWED when it worked. integration/sandbox_test.go runs every probe and fails on ALLOWED.
func init() {
	probe = runProbe
	wallLimit = 3 * time.Second
}

var probes = map[string]func(arg string) error{
	"read":      func(a string) error { _, err := os.ReadFile(a); return err },
	"list":      func(a string) error { _, err := os.ReadDir(a); return err },
	"write":     func(a string) error { return os.WriteFile(a, []byte("x"), 0o600) },
	"tcp":       probeTCP,
	"udp":       probeUDP,
	"exec":      func(a string) error { return exec.Command(a).Run() },
	"fork":      probeFork,
	"mmap-exec": probeMmapExec,
	"ptrace":    func(string) error { return syscall.PtraceAttach(1) },
	"signal":    probeSignal,
	"tgkill":    probeTgkill,
	"prlimit":   probePrlimit,
	"alloc":     probeAlloc,
	"hang":      func(string) error { select {} },
}

func runProbe(args []string) int {
	fn, ok := probes[args[0]]
	if !ok {
		fmt.Println("unknown probe")
		return 2
	}
	arg := ""
	if len(args) > 1 {
		arg = args[1]
	}
	if err := fn(arg); err != nil {
		fmt.Println("BLOCKED", err)
		return 0
	}
	fmt.Println("ALLOWED")
	return 0
}

func probeTCP(addr string) error {
	c, err := net.DialTimeout("tcp", addr, time.Second)
	if err == nil {
		c.Close()
	}
	return err
}

func probeUDP(addr string) error {
	c, err := net.Dial("udp", addr)
	if err != nil {
		return err
	}
	defer c.Close()
	_, err = c.Write([]byte("x"))
	return err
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

// probeAlloc touches the given number of MiB; the DATA limit of the sandbox must stop it.
func probeAlloc(mib string) error {
	n, _ := strconv.Atoi(mib)
	buf := make([]byte, n<<20)
	for i := 0; i < len(buf); i += 4096 {
		buf[i] = 1
	}
	return nil
}
