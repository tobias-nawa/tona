// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build (linux || darwin || windows) && cgo

// Package integration runs the built tona-parse as a hostile document would behave. It is its own package because a
// test binary that links tona-parse would sandbox itself.
package integration

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

const (
	exitFailed  = 1
	exitUsage   = 2
	exitTimeout = 4
)

func parserBinary(t *testing.T, withProbe bool) string {
	t.Helper()
	return buildParserBinary(t, withProbe, "")
}

func buildParserBinary(t *testing.T, withProbe bool, ldflags string) string {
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
	if ldflags != "" {
		args = append(args, "-ldflags", ldflags)
	}
	args = append(args, "-o", bin, "../cmd/tona-parse")
	out, err := exec.Command("go", args...).CombinedOutput()
	if err != nil {
		t.Fatalf("go build: %v\n%s", err, out)
	}
	if runtime.GOOS == "windows" {
		stageAdjacentPDFiumDLL(t, filepath.Dir(bin))
	}
	return bin
}

// stageAdjacentPDFiumDLL places pdfium.dll next to the built tona-parse.exe so a zero-PATH
// Windows AppContainer process can load it without inheriting PATH.
func stageAdjacentPDFiumDLL(t *testing.T, dir string) {
	t.Helper()
	src, err := exec.LookPath("pdfium.dll")
	if err != nil {
		return
	}
	data, err := os.ReadFile(src)
	if err != nil {
		t.Fatalf("read %s: %v", src, err)
	}
	dst := filepath.Join(dir, "pdfium.dll")
	if err := os.WriteFile(dst, data, 0o600); err != nil {
		t.Fatalf("write %s: %v", dst, err)
	}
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
	return startProcess(t, bin, stdin, args...)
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
		if !strings.HasPrefix(status, "appcontainer+job-object+") {
			t.Fatalf("expected Windows sandbox appcontainer+job-object+*, got %q", status)
		}
	default:
		t.Fatalf("unexpected platform %s with sandbox %q", runtime.GOOS, status)
	}
}
