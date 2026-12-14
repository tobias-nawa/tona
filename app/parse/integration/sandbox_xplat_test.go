// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build (darwin || windows) && cgo

package integration

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func probeBinary(t *testing.T) string {
	t.Helper()
	return parserBinary(t, true)
}

func stopped(o outcome) bool {
	if strings.Contains(o.stdout, "ALLOWED") {
		return false
	}
	return strings.Contains(o.stdout, "BLOCKED") || o.signaled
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
	bin := parserBinary(t, false)
	o := start(t, bin, []byte("a,b\n1,2\n"), "--kind", "csv")
	if o.code != 0 || o.signaled {
		t.Fatalf("tona-parse csv failed: %v", o)
	}
	var res struct{ Sandbox string }
	if err := json.Unmarshal([]byte(o.stdout), &res); err != nil {
		t.Fatalf("%v: %v", err, o)
	}
	assertActiveSandbox(t, res.Sandbox)
}

func TestUsageErrors(t *testing.T) {
	bin := parserBinary(t, false)
	if o := start(t, bin, []byte("x"), "--kind", "unknown"); o.code != exitUsage {
		t.Errorf("unknown kind: %v", o)
	}
	if o := start(t, bin, []byte("not a pdf"), "--kind", "pdf"); o.code != exitFailed || o.stdout != "" {
		t.Errorf("not a pdf: %v", o)
	}
}

func TestHostileFileCannotWrite(t *testing.T) {
	bin := probeBinary(t)
	target := filepath.Join(t.TempDir(), "new.txt")
	mustStop(t, bin, "write", target)
	if _, err := os.Stat(target); err == nil {
		t.Fatal("the file was created")
	}
}

func TestHostileFileCannotStartAProcess(t *testing.T) {
	bin := probeBinary(t)
	mustStop(t, bin, "exec", bin)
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
