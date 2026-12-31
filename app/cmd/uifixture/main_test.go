// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"bufio"
	"fmt"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/documents"
)

func TestParsePort(t *testing.T) {
	for _, tc := range []struct {
		raw  string
		want int
		ok   bool
	}{
		{"0", 0, true},
		{"18701", 18701, true},
		{"65535", 65535, true},
		{"", 0, false},
		{"8662", 0, false},
		{"8667", 0, false},
		{"-1", 0, false},
		{"65536", 0, false},
		{"abc", 0, false},
	} {
		got, err := parsePort(tc.raw)
		if (err == nil) != tc.ok {
			t.Errorf("parsePort(%q) err=%v, want ok=%v", tc.raw, err, tc.ok)
		}
		if tc.ok && got != tc.want {
			t.Errorf("parsePort(%q) = %d, want %d", tc.raw, got, tc.want)
		}
	}
}

func TestBindListenersParallelEphemeral(t *testing.T) {
	const count = 10
	bound := make([]*boundListeners, count)
	errs := make([]error, count)
	var wg sync.WaitGroup
	wg.Add(count)
	for i := range count {
		dir := t.TempDir()
		go func(idx int) {
			defer wg.Done()
			bound[idx], errs[idx] = bindListeners(0, 0, 0, filepath.Join(dir, "active-model"))
		}(i)
	}
	wg.Wait()
	defer func() {
		for _, b := range bound {
			if b != nil {
				_ = b.appLn.Close()
				_ = b.ctlLn.Close()
				_ = b.eng.set("down")
			}
		}
	}()
	seen := make(map[int]bool, count*3)
	for i := range count {
		if errs[i] != nil {
			t.Fatalf("instance %d failed to bind: %v", i, errs[i])
		}
		b := bound[i]
		for _, p := range []int{b.appPort, b.ctlPort, b.eng.port} {
			if p <= 0 {
				t.Fatalf("instance %d bound invalid port %d", i, p)
			}
			if seen[p] {
				t.Fatalf("duplicate bound port %d across parallel listeners", p)
			}
			seen[p] = true
		}
	}
}

func TestBindListenersExplicitCollisionCleansUp(t *testing.T) {
	busy, busyPort, err := listenLoopback(0)
	if err != nil {
		t.Fatalf("listenLoopback: %v", err)
	}
	defer busy.Close()
	if _, err := bindListeners(busyPort, 0, 0, filepath.Join(t.TempDir(), "active-model")); err == nil {
		t.Fatalf("expected bind error for busy app port %d", busyPort)
	}
	if _, err := bindListeners(0, busyPort, 0, filepath.Join(t.TempDir(), "active-model")); err == nil {
		t.Fatalf("expected bind error for busy control port %d", busyPort)
	}
	if _, err := bindListeners(0, 0, busyPort, filepath.Join(t.TempDir(), "active-model")); err == nil {
		t.Fatalf("expected bind error for busy engine port %d", busyPort)
	}
}

func TestStartFixtureEphemeral(t *testing.T) {
	fx, err := startFixture(t.TempDir(), 0, 0, 0)
	if err != nil {
		t.Fatalf("startFixture: %v", err)
	}
	defer fx.close()
	want := fmt.Sprintf(
		"ready http://127.0.0.1:%d/#token=%s control=%d engine=%d",
		fx.appPort, token, fx.ctlPort, fx.enginePort,
	)
	if got := fx.readyLine(); got != want {
		t.Fatalf("readyLine() = %q, want %q", got, want)
	}
	resp, err := http.Get(fmt.Sprintf("http://127.0.0.1:%d/", fx.appPort))
	if err != nil {
		t.Fatalf("GET app root: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET app root status = %d, want 200", resp.StatusCode)
	}
	for _, state := range []string{"down", "up"} {
		req, err := http.NewRequest(
			http.MethodPost,
			fmt.Sprintf("http://127.0.0.1:%d/engine?state=%s", fx.ctlPort, state),
			nil,
		)
		if err != nil {
			t.Fatalf("new request: %v", err)
		}
		ctlResp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("POST control state=%s: %v", state, err)
		}
		_ = ctlResp.Body.Close()
		if ctlResp.StatusCode != http.StatusOK {
			t.Fatalf("POST control state=%s status = %d, want 200", state, ctlResp.StatusCode)
		}
	}
}

// TestTodosBadgeIgnoresWallClock pins the rail badge (open todos due today or overdue) the browser baselines show.
func TestTodosBadgeIgnoresWallClock(t *testing.T) {
	dir := t.TempDir()
	docs, err := documents.Open(filepath.Join(dir, "documents"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = docs.Close() })
	if err := seedDocuments(docs); err != nil {
		t.Fatal(err)
	}
	st, err := seedTodos(dir, nil, docs)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = st.Close() })
	res, err := st.List("today", "")
	if err != nil {
		t.Fatal(err)
	}
	if res.Counts.Today != 3 {
		t.Fatalf("badge = %d, want 3", res.Counts.Today)
	}
}

type startedCmd struct {
	cmd  *exec.Cmd
	done chan struct{}
	err  error
}

func startFixtureCmd(t *testing.T, cmd *exec.Cmd) *startedCmd {
	t.Helper()
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	sc := &startedCmd{cmd: cmd, done: make(chan struct{})}
	go func() {
		sc.err = cmd.Wait()
		close(sc.done)
	}()
	t.Cleanup(func() {
		_ = cmd.Process.Kill()
		<-sc.done
	})
	return sc
}

func (sc *startedCmd) wait(d time.Duration) error {
	select {
	case <-sc.done:
		return sc.err
	case <-time.After(d):
		_ = sc.cmd.Process.Kill()
		<-sc.done
		return fmt.Errorf("process did not exit within %v", d)
	}
}

// A browser run that is cancelled or times out sends SIGTERM. The data folder must go with the process, or thousands
// of them fill the inodes of a RAM-backed temp folder.
func TestSignalRemovesTheDataFolder(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("a process cannot be sent SIGTERM on Windows")
	}
	bin := filepath.Join(t.TempDir(), "uifixture")
	if out, err := exec.Command("go", "build", "-o", bin, ".").CombinedOutput(); err != nil {
		t.Fatalf("build: %v\n%s", err, out)
	}
	for _, sig := range []os.Signal{syscall.SIGTERM, os.Interrupt} {
		parent := t.TempDir()
		cmd := exec.Command(bin, "-port", "0", "-control-port", "0", "-engine-port", "0", "-tmp-dir", parent)
		out, err := cmd.StdoutPipe()
		if err != nil {
			t.Fatal(err)
		}
		sc := startFixtureCmd(t, cmd)
		line, err := bufio.NewReader(out).ReadString('\n')
		if err != nil || !strings.HasPrefix(line, "ready ") {
			t.Fatalf("no ready line: %q %v", line, err)
		}
		if left, _ := os.ReadDir(parent); len(left) != 1 {
			t.Fatalf("while running, %s holds %d entries, want 1", parent, len(left))
		}
		// What a restore leaves beside the data folder must go as well.
		root, _ := os.ReadDir(parent)
		if err := os.Mkdir(filepath.Join(parent, root[0].Name(), "data.pre-restore-20260101-000000"), 0o700); err != nil {
			t.Fatal(err)
		}
		if err := cmd.Process.Signal(sig); err != nil {
			t.Fatal(err)
		}
		if err := sc.wait(15 * time.Second); err != nil {
			t.Errorf("%v: the fixture exited with %v, want a clean exit", sig, err)
		}
		if left, _ := os.ReadDir(parent); len(left) != 0 {
			t.Errorf("%v left %d entries in %s", sig, len(left), parent)
		}
	}
}

// A test run that is killed cannot send a signal. With -exit-on-stdin-eof the fixture ends and removes its folder when
// the pipe from the caller closes.
func TestClosedStdinRemovesTheDataFolder(t *testing.T) {
	bin := filepath.Join(t.TempDir(), "uifixture")
	if runtime.GOOS == "windows" {
		bin += ".exe"
	}
	if out, err := exec.Command("go", "build", "-o", bin, ".").CombinedOutput(); err != nil {
		t.Fatalf("build: %v\n%s", err, out)
	}
	parent := t.TempDir()
	cmd := exec.Command(bin, "-port", "0", "-control-port", "0", "-engine-port", "0", "-tmp-dir", parent, "-exit-on-stdin-eof")
	in, err := cmd.StdinPipe()
	if err != nil {
		t.Fatal(err)
	}
	out, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatal(err)
	}
	sc := startFixtureCmd(t, cmd)
	if line, err := bufio.NewReader(out).ReadString('\n'); err != nil || !strings.HasPrefix(line, "ready ") {
		t.Fatalf("no ready line: %q %v", line, err)
	}
	if left, _ := os.ReadDir(parent); len(left) != 1 {
		t.Fatalf("while running, %s holds %d entries, want 1", parent, len(left))
	}
	_ = in.Close()
	if err := sc.wait(15 * time.Second); err != nil {
		t.Errorf("the fixture exited with %v, want a clean exit", err)
	}
	if left, _ := os.ReadDir(parent); len(left) != 0 {
		t.Errorf("a closed stdin left %d entries in %s", len(left), parent)
	}
}

func TestSlowGateLatch(t *testing.T) {
	var g slowGate
	g.hold(true, true)
	latch := g.take()
	if latch == nil || latch.prefill == nil || latch.tail == nil {
		t.Fatalf("expected prefill and tail channels, got %+v", latch)
	}
	if second := g.take(); second != nil {
		t.Fatalf("expected one-shot latch to clear on take, got %+v", second)
	}
	g.release("prefill")
	select {
	case <-latch.prefill:
	default:
		t.Fatal("prefill channel was not closed after release")
	}
	g.release("tail")
	select {
	case <-latch.tail:
	default:
		t.Fatal("tail channel was not closed after release")
	}
	g.hold(true, true)
	g.reset()
	if g.take() != nil {
		t.Fatal("reset did not clear armed latch")
	}
}
