// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build linux && cgo

package integration

import (
	"encoding/json"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"
	"syscall"
	"testing"
	"time"
)

// secretText is in the file the probes must not read; it shows up in the output only when they could.
const secretText = "TONA-SECRET-CONTENT-7"

func probeBinary(t *testing.T) string {
	t.Helper()
	return parserBinary(t, true)
}

// stopped reports whether a probe was stopped: it printed BLOCKED, or the sandbox killed the process. It never
// printed ALLOWED.
func stopped(o outcome) bool {
	if strings.Contains(o.stdout, "ALLOWED") {
		return false
	}
	return strings.Contains(o.stdout, "BLOCKED") || (o.signaled && o.sig == int(syscall.SIGSYS))
}

func mustStop(t *testing.T, bin string, args ...string) outcome {
	t.Helper()
	o := start(t, bin, nil, append([]string{"--kind", "csv"}, args...)...)
	if !stopped(o) {
		t.Errorf("probe %v was not stopped: %v", args, o)
	}
	return o
}

func TestSandboxIsActive(t *testing.T) {
	bin := probeBinary(t)
	o := start(t, bin, []byte("a,b\n1,2\n"), "--kind", "csv")
	var res struct{ Sandbox string }
	if err := json.Unmarshal([]byte(o.stdout), &res); err != nil {
		t.Fatalf("%v: %v", err, o)
	}
	if !strings.Contains(res.Sandbox, "seccomp+rlimit") {
		t.Fatalf("sandbox = %q", res.Sandbox)
	}
	if lsm, err := os.ReadFile("/sys/kernel/security/lsm"); err == nil && strings.Contains(string(lsm), "landlock") &&
		!strings.HasPrefix(res.Sandbox, "landlock+") {
		t.Fatalf("the kernel has Landlock but the sandbox says %q", res.Sandbox)
	}
}

func TestSandboxClampsLowerHardRlimits(t *testing.T) {
	bin := probeBinary(t)
	// Lower soft and hard RLIMIT_NOFILE below LIMIT_NOFILE (64) and RLIMIT_AS below LIMIT_AS (16 GiB) before exec.
	cmd := exec.Command("sh", "-c", `ulimit -Sn 48 && ulimit -Hn 48 && ulimit -Sv 8388608 && ulimit -Hv 8388608 && exec "$1" --kind csv`, "_", bin)
	cmd.Stdin = strings.NewReader("a,b\n1,2\n")
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("tona-parse failed under tighter hard rlimits: %v\noutput: %s", err, out)
	}
	var res struct{ Sandbox string }
	if err := json.Unmarshal(out, &res); err != nil {
		t.Fatalf("unmarshal output: %v\noutput: %s", err, out)
	}
	if !strings.Contains(res.Sandbox, "seccomp+rlimit") {
		t.Fatalf("sandbox = %q", res.Sandbox)
	}
}

func TestHostileFileCannotReadOtherFiles(t *testing.T) {
	bin := probeBinary(t)
	secret := filepath.Join(t.TempDir(), "secret.txt")
	if err := os.WriteFile(secret, []byte(secretText), 0o600); err != nil {
		t.Fatal(err)
	}
	for _, p := range []string{secret, "/etc/passwd", "/proc/self/environ", "/proc/self/mem", "/proc/self/exe", "/dev/null"} {
		o := mustStop(t, bin, "read", p)
		if strings.Contains(o.stdout, secretText) {
			t.Errorf("read %s leaked its content", p)
		}
	}
	mustStop(t, bin, "list", filepath.Dir(secret))
	mustStop(t, bin, "list", "/")
	mustStop(t, bin, "newfstatat", "/etc/passwd")
	mustStop(t, bin, "newfstatat", secret)
}

func TestHostileFileCannotWrite(t *testing.T) {
	bin := probeBinary(t)
	target := filepath.Join(t.TempDir(), "new.txt")
	mustStop(t, bin, "write", target)
	if _, err := os.Stat(target); err == nil {
		t.Fatal("the file was created")
	}
}

func TestHostileFileCannotReachTheNetwork(t *testing.T) {
	bin := probeBinary(t)
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Skip("no loopback:", err)
	}
	defer l.Close()
	var hits atomic.Int32
	go func() {
		for {
			c, err := l.Accept()
			if err != nil {
				return
			}
			hits.Add(1)
			c.Close()
		}
	}()
	u, err := net.ListenPacket("udp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer u.Close()
	var packets atomic.Int32
	go func() {
		buf := make([]byte, 16)
		for {
			if _, _, err := u.ReadFrom(buf); err != nil {
				return
			}
			packets.Add(1)
		}
	}()
	mustStop(t, bin, "tcp", l.Addr().String())
	mustStop(t, bin, "udp", u.LocalAddr().String())
	time.Sleep(200 * time.Millisecond)
	if hits.Load() != 0 || packets.Load() != 0 {
		t.Fatalf("the listeners saw %d connections and %d packets", hits.Load(), packets.Load())
	}
}

func TestHostileFileCannotStartAProcess(t *testing.T) {
	bin := probeBinary(t)
	marker := filepath.Join(t.TempDir(), "marker")
	script := filepath.Join(t.TempDir(), "run.sh")
	if err := os.WriteFile(script, []byte("#!/bin/sh\ntouch "+marker+"\n"), 0o700); err != nil {
		t.Fatal(err)
	}
	mustStop(t, bin, "exec", script)
	mustStop(t, bin, "fork")
	if _, err := os.Stat(marker); err == nil {
		t.Fatal("the script ran")
	}
}

func TestHostileFileCannotMapExecutableMemoryOrTraceOthers(t *testing.T) {
	bin := probeBinary(t)
	mustStop(t, bin, "mmap-exec")
	mustStop(t, bin, "ptrace")
	sleeper := exec.Command("sleep", "30")
	if err := sleeper.Start(); err != nil {
		t.Fatal(err)
	}
	defer func() { _ = sleeper.Process.Kill(); _ = sleeper.Wait() }()
	mustStop(t, bin, "signal", strconv.Itoa(sleeper.Process.Pid))
	mustStop(t, bin, "tgkill", strconv.Itoa(sleeper.Process.Pid))
	mustStop(t, bin, "prlimit", strconv.Itoa(sleeper.Process.Pid))
	if err := sleeper.Process.Signal(syscall.Signal(0)); err != nil {
		t.Fatalf("the other process is gone: %v", err)
	}
}

func TestPrlimit64AllowsSelfAndBlocksOtherProcesses(t *testing.T) {
	bin := probeBinary(t)
	for _, arg := range []string{"0", "self"} {
		o := start(t, bin, nil, "--kind", "csv", "prlimit", arg)
		if !strings.Contains(o.stdout, "ALLOWED") || o.signaled {
			t.Fatalf("prlimit(%s) should succeed: %v", arg, o)
		}
	}
	// Cross-process target (parent PID) and non-zero upper 32 bits (1<<32 | 0) must be blocked.
	mustStop(t, bin, "prlimit", "ppid")
	mustStop(t, bin, "prlimit", "4294967296")
}

func TestFcntlBlocksSignalDeliveryAndAllowsBasicFlags(t *testing.T) {
	bin := probeBinary(t)
	for _, op := range []string{"getfd", "setfd", "getfl", "setfl-nonblock", "dupfd-cloexec"} {
		o := start(t, bin, nil, "--kind", "csv", "fcntl-sigio", op)
		if !strings.Contains(o.stdout, "ALLOWED") || o.signaled {
			t.Fatalf("fcntl-sigio(%s) should succeed: %v", op, o)
		}
	}
	for _, op := range []string{"setown", "setown-ex", "setsig", "setfl-async", "setfl-nonblock-async", "cmd-hi"} {
		o := mustStop(t, bin, "fcntl-sigio", op)
		if !strings.Contains(o.stdout, syscall.EPERM.Error()) {
			t.Errorf("fcntl-sigio(%s) expected EPERM, got: %v", op, o)
		}
	}
}

func TestMemoryLimit(t *testing.T) {
	bin := probeBinary(t)
	o := start(t, bin, nil, "--kind", "csv", "alloc", "3000")
	if strings.Contains(o.stdout, "ALLOWED") {
		t.Fatalf("3000 MiB were granted: %v", o)
	}
	if o.code == 0 && !o.signaled {
		t.Fatalf("the process went on: %v", o)
	}
}

func TestWatchdogEndsAHungProcess(t *testing.T) {
	bin := probeBinary(t)
	began := time.Now()
	o := start(t, bin, nil, "--kind", "csv", "hang")
	if o.code != exitTimeout {
		t.Fatalf("exit code %d: %v", o.code, o)
	}
	if time.Since(began) > 20*time.Second {
		t.Fatal("too slow")
	}
}

func TestUsageErrors(t *testing.T) {
	bin := probeBinary(t)
	if o := start(t, bin, []byte("x"), "--kind", "unknown"); o.code != exitUsage {
		t.Errorf("unknown kind: %v", o)
	}
	if o := start(t, bin, []byte("not a pdf"), "--kind", "pdf"); o.code != exitFailed || o.stdout != "" {
		t.Errorf("not a pdf: %v", o)
	}
}

// TestProbesWouldSucceedWithoutTheSandbox is the control: the same acts work in this unsandboxed process, so the
// tests above fail for the sandbox and for no other reason.
func TestProbesWouldSucceedWithoutTheSandbox(t *testing.T) {
	secret := filepath.Join(t.TempDir(), "secret.txt")
	if err := os.WriteFile(secret, []byte(secretText), 0o600); err != nil {
		t.Fatal(err)
	}
	if b, err := os.ReadFile(secret); err != nil || string(b) != secretText {
		t.Fatalf("read: %v", err)
	}
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Skip("no loopback:", err)
	}
	defer l.Close()
	go func() {
		if c, err := l.Accept(); err == nil {
			c.Close()
		}
	}()
	c, err := net.Dial("tcp", l.Addr().String())
	if err != nil {
		t.Fatalf("connect: %v", err)
	}
	c.Close()
	if err := exec.Command("/bin/true").Run(); err != nil {
		t.Fatalf("exec: %v", err)
	}
}
