// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package enginectl

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"
)

// fakeTona writes a program that records its arguments and answers like tona; the real tona-server never starts.
func fakeTona(t *testing.T, script string) string {
	t.Helper()
	if runtime.GOOS == "windows" {
		t.Skip("shell script")
	}
	p := filepath.Join(t.TempDir(), "tona")
	if err := os.WriteFile(p, []byte("#!/bin/sh\n"+script+"\n"), 0o700); err != nil {
		t.Fatal(err)
	}
	return p
}

func wait(t *testing.T, c *Controller) Job {
	t.Helper()
	for i := 0; i < 200; i++ {
		if j := c.Job(); j != nil && j.State != "running" {
			return *j
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatal("job did not finish")
	return Job{}
}

func TestStartAndStopRunTheFixedProgram(t *testing.T) {
	rec := filepath.Join(t.TempDir(), "args")
	bin := fakeTona(t, `echo "$@" >> `+rec+`; echo "started on port 8662"`)
	c, err := New(bin, "")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	if c.Job() != nil {
		t.Error("job before any start")
	}
	if _, err := c.Begin("start"); err != nil {
		t.Fatal(err)
	}
	j := wait(t, c)
	if j.State != "ok" || j.Action != "start" || !strings.Contains(j.Output, "started on port 8662") {
		t.Errorf("start: %+v", j)
	}
	if _, err := c.Begin("stop"); err != nil {
		t.Fatal(err)
	}
	wait(t, c)
	if got, _ := os.ReadFile(rec); string(got) != "start\nstop\n" {
		t.Errorf("arguments: %q", got)
	}
	for _, a := range []string{"restart", "status", "--help", "start; rm -rf /", "", "Start"} {
		if _, err := c.Begin(a); !errors.Is(err, ErrAction) {
			t.Errorf("Begin(%q): %v", a, err)
		}
	}
}

func TestOnlyOneJobAtATime(t *testing.T) {
	release := make(chan struct{})
	c, _ := New(fakeTona(t, "true"), "")
	defer c.Close()
	c.run = func(ctx context.Context, name string, args ...string) (string, error) {
		<-release
		return "done", nil
	}
	if _, err := c.Begin("start"); err != nil {
		t.Fatal(err)
	}
	if _, err := c.Begin("stop"); !errors.Is(err, ErrBusy) {
		t.Errorf("second job: %v", err)
	}
	if j := c.Job(); j.State != "running" {
		t.Errorf("state: %+v", j)
	}
	close(release)
	wait(t, c)
	if _, err := c.Begin("stop"); err != nil {
		t.Errorf("after the job: %v", err)
	}
}

func TestFailedStartCarriesOutputAndLogTail(t *testing.T) {
	logFile := filepath.Join(t.TempDir(), "server.log")
	var lines []string
	for i := 1; i <= 50; i++ {
		lines = append(lines, "log line "+string(rune('A'+i%26))+strings.Repeat("x", i))
	}
	_ = os.WriteFile(logFile, []byte(strings.Join(lines, "\n")+"\nout of memory\n"), 0o600)
	c, _ := New(fakeTona(t, `echo "the server did not start"; exit 1`), logFile)
	defer c.Close()
	_, _ = c.Begin("start")
	j := wait(t, c)
	if j.State != "failed" || !strings.Contains(j.Output, "did not start") {
		t.Errorf("job: %+v", j)
	}
	if !strings.HasSuffix(j.Log, "out of memory") || strings.Count(j.Log, "\n") != logLines-1 {
		t.Errorf("log tail has %d lines: %q", strings.Count(j.Log, "\n")+1, j.Log)
	}
	// A failed stop has no log; a missing log file gives none.
	_, _ = c.Begin("stop")
	if j := wait(t, c); j.State != "failed" || j.Log != "" {
		t.Errorf("stop: %+v", j)
	}
	c.logFile = filepath.Join(t.TempDir(), "none")
	if c.tail(time.Now()) != "" {
		t.Error("tail of a missing file")
	}
}

func TestJournalIsReadForAFailedStartOnLinux(t *testing.T) {
	c, _ := New(fakeTona(t, "exit 1"), "")
	defer c.Close()
	c.now = func() time.Time { return time.Unix(1796000001, 0) }
	var asked []string
	c.run = func(ctx context.Context, name string, args ...string) (string, error) {
		asked = append(asked, name+" "+strings.Join(args, " "))
		if name == "journalctl" {
			return "unit log", nil
		}
		return "", errors.New("exit status 1")
	}
	_, _ = c.Begin("start")
	j := wait(t, c)
	if runtime.GOOS == "linux" {
		if j.Log != "unit log" || asked[1] != "journalctl --user -u tona-server --since @1796000001 -n 20 --no-pager -o cat" {
			t.Errorf("log %q, commands %q", j.Log, asked)
		}
	}
}

func TestTimeoutEndsTheJob(t *testing.T) {
	c, _ := New(fakeTona(t, "true"), "")
	defer c.Close()
	c.run = func(ctx context.Context, name string, args ...string) (string, error) {
		<-ctx.Done()
		return "", ctx.Err()
	}
	c.cancel() // Close during a job: the job ends and the controller can be closed
	_, _ = c.Begin("start")
	if j := wait(t, c); j.State != "failed" || !strings.Contains(j.Output, "too long") {
		t.Errorf("job: %+v", j)
	}
}

func TestProgramChecks(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("modes")
	}
	dir := t.TempDir()
	write := func(name string, mode os.FileMode) string {
		p := filepath.Join(dir, name)
		_ = os.WriteFile(p, []byte("#!/bin/sh\n"), mode)
		_ = os.Chmod(p, mode)
		return p
	}
	if _, err := New(write("good", 0o755), ""); err != nil {
		t.Errorf("good program: %v", err)
	}
	for name, p := range map[string]string{
		"relative":       "tona",
		"missing":        filepath.Join(dir, "nope"),
		"directory":      dir,
		"not executable": write("plain", 0o600),
		"group-writable": write("gw", 0o775),
		"world-writable": write("ww", 0o777),
	} {
		if _, err := New(p, ""); err == nil {
			t.Errorf("%s accepted", name)
		}
	}
}

func TestFindPrefersTheProgramNextToTheApp(t *testing.T) {
	bin := fakeTona(t, "true")
	if got, err := Find(filepath.Join(filepath.Dir(bin), "tona-app")); err != nil || got != bin {
		t.Errorf("Find: %q %v", got, err)
	}
	t.Setenv("PATH", filepath.Dir(bin))
	if got, err := Find(""); err != nil || got != bin {
		t.Errorf("Find on PATH: %q %v", got, err)
	}
	t.Setenv("PATH", t.TempDir())
	if _, err := Find(""); err == nil {
		t.Error("Find without a program")
	}
}

func TestCleanOutput(t *testing.T) {
	if got := clean("ok\x1b[31mred\x00\x07\tx\xff\u0085end\n\n"); got != "ok[31mred\tx?end" {
		t.Errorf("clean: %q", got)
	}
	long := strings.Repeat("0123456789\n", 2000)
	if got := clean(long); len(got) > maxOutput || strings.Count(got, "\n") >= logLines {
		t.Errorf("long output: %d bytes, %d lines", len(got), strings.Count(got, "\n"))
	}
}

func TestRunnerReturnsOutputAndError(t *testing.T) {
	out, err := execRunner(context.Background(), fakeTona(t, `echo out; echo err >&2; exit 3`), "start")
	if err == nil || !strings.Contains(out, "out") || !strings.Contains(out, "err") {
		t.Errorf("%q %v", out, err)
	}
}

func TestTailUsesServerLogOnMacOSAndWindowsWithoutJournalctl(t *testing.T) {
	dir := t.TempDir()
	called := false
	neverRun := func(ctx context.Context, name string, args ...string) (string, error) {
		called = true
		return "", errors.New("unexpected runner call: " + name)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	// macOS: reads $HOME/.local/state/tona/server.log without invoking journalctl.
	macLog := filepath.Join(dir, "mac", ".local", "state", "tona", "server.log")
	if err := os.MkdirAll(filepath.Dir(macLog), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(macLog, []byte("mac line 1\nmac failed\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	macEnv := map[string]string{"HOME": filepath.Join(dir, "mac")}
	cMac := &Controller{goos: "darwin", getenv: func(k string) string { return macEnv[k] }, run: neverRun, ctx: ctx, cancel: cancel}
	if got := cMac.tail(time.Now()); got != "mac line 1\nmac failed" {
		t.Errorf("darwin tail: %q", got)
	}
	if called {
		t.Error("darwin tail must not invoke journalctl")
	}

	// Windows: reads %LOCALAPPDATA%/tona/state/server.log without invoking journalctl.
	winLog := filepath.Join(dir, "win", "tona", "state", "server.log")
	if err := os.MkdirAll(filepath.Dir(winLog), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(winLog, []byte("win line 1\nwin failed\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	winEnv := map[string]string{"LOCALAPPDATA": filepath.Join(dir, "win")}
	cWin := &Controller{goos: "windows", getenv: func(k string) string { return winEnv[k] }, run: neverRun, ctx: ctx, cancel: cancel}
	if got := cWin.tail(time.Now()); got != "win line 1\nwin failed" {
		t.Errorf("windows tail: %q", got)
	}
	if called {
		t.Error("windows tail must not invoke journalctl")
	}

	// Linux: uses journalctl --user -u tona-server.
	var gotCmd string
	cLin := &Controller{goos: "linux", run: func(ctx context.Context, name string, args ...string) (string, error) {
		gotCmd = name + " " + strings.Join(args, " ")
		return "journal line", nil
	}, ctx: ctx, cancel: cancel}
	if got := cLin.tail(time.Unix(100, 0)); got != "journal line" || !strings.HasPrefix(gotCmd, "journalctl --user -u tona-server") {
		t.Errorf("linux tail: got=%q cmd=%q", got, gotCmd)
	}
}
