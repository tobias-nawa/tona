// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build (darwin || windows) && cgo

package integration

import (
	"encoding/json"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

const xplatSecretText = "TONA-SECRET-CONTENT-7"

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

func TestHostileFileCannotReadOtherFiles(t *testing.T) {
	bin := probeBinary(t)
	secret := filepath.Join(t.TempDir(), "secret.txt")
	if err := os.WriteFile(secret, []byte(xplatSecretText), 0o600); err != nil {
		t.Fatal(err)
	}
	targets := []string{secret}
	if runtime.GOOS == "darwin" {
		targets = append(targets, "/etc/passwd")
	}
	for _, p := range targets {
		o := mustStop(t, bin, "read", p)
		if strings.Contains(o.stdout, xplatSecretText) {
			t.Errorf("read %s leaked its content", p)
		}
	}
	mustStop(t, bin, "list", filepath.Dir(secret))
	if runtime.GOOS == "darwin" {
		mustStop(t, bin, "list", "/")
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
	mustStop(t, bin, "exec", bin)
	if runtime.GOOS == "windows" {
		cmdExe := filepath.Join(os.Getenv("SystemRoot"), "System32", "cmd.exe")
		if _, err := os.Stat(cmdExe); err != nil {
			if found, lookErr := exec.LookPath("cmd.exe"); lookErr == nil {
				cmdExe = found
			}
		}
		mustStop(t, bin, "exec", cmdExe)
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
