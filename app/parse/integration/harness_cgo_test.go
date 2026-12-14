// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build (linux || darwin || windows) && cgo

// Package integration runs the built tona-parse as a hostile document would behave. It is its own package because a
// test binary that links tona-parse would sandbox itself.
package integration

import (
	"bytes"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"
)

const (
	exitFailed  = 1
	exitUsage   = 2
	exitTimeout = 4
)

func parserBinary(t *testing.T, withProbe bool) string {
	t.Helper()
	name := "tona-parse"
	if runtime.GOOS == "windows" {
		name = "tona-parse.exe"
	}
	bin := filepath.Join(t.TempDir(), name)
	args := []string{"build"}
	if withProbe {
		args = append(args, "-tags", "probe")
	}
	args = append(args, "-o", bin, "../cmd/tona-parse")
	out, err := exec.Command("go", args...).CombinedOutput()
	if err != nil {
		t.Fatalf("go build: %v\n%s", err, out)
	}
	return bin
}

type outcome struct {
	stdout, stderr string
	code           int
	signaled       bool
	sig            int
}

func (o outcome) String() string {
	return fmt.Sprintf("stdout=%q stderr=%q code=%d signaled=%v sig=%d",
		strings.TrimSpace(o.stdout), strings.TrimSpace(o.stderr), o.code, o.signaled, o.sig)
}

func start(t *testing.T, bin string, stdin []byte, args ...string) outcome {
	t.Helper()
	cmd := exec.Command(bin, args...)
	cmd.Stdin = bytes.NewReader(stdin)
	var so, se bytes.Buffer
	cmd.Stdout, cmd.Stderr = &so, &se
	done := make(chan error, 1)
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	go func() { done <- cmd.Wait() }()
	select {
	case <-done:
	case <-time.After(40 * time.Second):
		_ = cmd.Process.Kill()
		t.Fatalf("%v did not end", args)
	}
	signaled, sig := extractSignal(cmd.ProcessState)
	return outcome{
		stdout:   so.String(),
		stderr:   se.String(),
		code:     cmd.ProcessState.ExitCode(),
		signaled: signaled,
		sig:      sig,
	}
}

func assertActiveSandbox(t *testing.T, status string) {
	t.Helper()
	switch runtime.GOOS {
	case "linux":
		if !strings.Contains(status, "seccomp+rlimit") {
			t.Fatalf("expected active Linux sandbox, got %q", status)
		}
		if lsm, err := os.ReadFile("/sys/kernel/security/lsm"); err == nil && strings.Contains(string(lsm), "landlock") &&
			!strings.HasPrefix(status, "landlock+") {
			t.Fatalf("kernel has Landlock but sandbox says %q", status)
		}
	case "darwin":
		if status != "seatbelt+rlimit+stdio" {
			t.Fatalf("expected macOS sandbox seatbelt+rlimit+stdio, got %q", status)
		}
	case "windows":
		if !strings.HasPrefix(status, "job-object+token+") {
			t.Fatalf("expected Windows sandbox job-object+token+*, got %q", status)
		}
	default:
		t.Fatalf("unexpected platform %s with sandbox %q", runtime.GOOS, status)
	}
}
