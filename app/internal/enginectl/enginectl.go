// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Package enginectl starts and stops the Tona engine for the app. It runs one fixed program, the `tona` command of
// the installation, with one of two fixed arguments. Nothing the browser sends reaches a command line, an environment
// variable or a path: `tona start` knows how the engine is installed (user service of a release, recipe of a
// checkout), and tona-app only asks it.
package enginectl

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"
	"unicode/utf8"
)

const (
	maxOutput = 4 << 10
	logLines  = 20
	// startLimit: `tona start` of a checkout builds first (the limit of every wait in the project is 10 minutes)
	startLimit = 15 * time.Minute
	stopLimit  = 2 * time.Minute
)

// journalUnit is the user service `tona start` installs for a release.
const journalUnit = "tona-server"

var (
	// ErrBusy is returned while an earlier start or stop is still running.
	ErrBusy = errors.New("another start or stop is running")
	// ErrAction is returned for anything but start and stop.
	ErrAction = errors.New("only start and stop are offered")
)

// Job is the state of the last start or stop. State is running, ok or failed.
type Job struct {
	Action   string    `json:"action"`
	State    string    `json:"state"`
	Output   string    `json:"output"`
	Log      string    `json:"log,omitempty"`
	Started  time.Time `json:"started"`
	Finished time.Time `json:"finished,omitzero"`
}

// Runner runs a program and returns its combined output and its error. Tests replace it.
type Runner func(ctx context.Context, name string, args ...string) (string, error)

// Controller runs at most one job at a time.
type Controller struct {
	bin     string
	logFile string
	goos    string
	getenv  func(string) string
	run     Runner
	ctx     context.Context
	cancel  context.CancelFunc
	wg      sync.WaitGroup
	mu      sync.Mutex
	job     *Job
	now     func() time.Time
}

// Find returns the `tona` program that belongs to this installation: the one next to tona-app, else the first on
// PATH, resolved once at start so that later changes of PATH do not matter.
func Find(self string) (string, error) {
	name := "tona"
	if runtime.GOOS == "windows" {
		name = "tona.exe"
	}
	if self != "" {
		if p := filepath.Join(filepath.Dir(self), name); usable(p) == nil {
			return p, nil
		}
	}
	p, err := exec.LookPath("tona")
	if err != nil {
		return "", errors.New("no tona program found next to tona-app or on PATH")
	}
	if p, err = filepath.Abs(p); err != nil {
		return "", err
	}
	return p, usable(p)
}

// usable checks the program: an absolute path to an executable regular file that no other user can write.
func usable(p string) error {
	if !filepath.IsAbs(p) {
		return fmt.Errorf("%s: give an absolute path", p)
	}
	info, err := os.Stat(p)
	if err != nil {
		return err
	}
	if !info.Mode().IsRegular() || (runtime.GOOS != "windows" && info.Mode()&0o111 == 0) {
		return fmt.Errorf("%s is not an executable file", p)
	}
	if runtime.GOOS != "windows" && info.Mode().Perm()&0o022 != 0 {
		return fmt.Errorf("%s can be changed by other users", p)
	}
	return nil
}

// New returns a controller for the given tona program. logFile, when set, is the file whose tail explains a failed
// start; without it Linux reads the journal of the user service and macOS/Windows read Tona's default server.log.
func New(bin, logFile string) (*Controller, error) {
	if err := usable(bin); err != nil {
		return nil, err
	}
	ctx, cancel := context.WithCancel(context.Background())
	return &Controller{bin: bin, logFile: logFile, goos: runtime.GOOS, getenv: os.Getenv, run: execRunner, ctx: ctx,
		cancel: cancel, now: func() time.Time { return time.Now().UTC() }}, nil
}

// Close ends a running job and waits for it.
func (c *Controller) Close() {
	c.cancel()
	c.wg.Wait()
}

// Bin is the program the controller runs, for the Settings page.
func (c *Controller) Bin() string { return c.bin }

// Job returns the last job, or nil.
func (c *Controller) Job() *Job {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.job == nil {
		return nil
	}
	j := *c.job
	return &j
}

// Begin starts "start" or "stop" in the background and returns at once; Job tells how it went.
func (c *Controller) Begin(action string) (Job, error) {
	limit := startLimit
	switch action {
	case "start":
	case "stop":
		limit = stopLimit
	default:
		return Job{}, ErrAction
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.job != nil && c.job.State == "running" {
		return Job{}, ErrBusy
	}
	c.job = &Job{Action: action, State: "running", Started: c.now()}
	j := *c.job
	c.wg.Add(1)
	go c.work(action, limit)
	return j, nil
}

func (c *Controller) work(action string, limit time.Duration) {
	defer c.wg.Done()
	started := c.now()
	ctx, cancel := context.WithTimeout(c.ctx, limit)
	defer cancel()
	out, err := c.run(ctx, c.bin, action) // the argument is one of the two constants checked in Begin
	state := "ok"
	if err != nil {
		state = "failed"
		if ctx.Err() != nil {
			out += "\ntona " + action + " took too long and was ended"
		}
	}
	log := ""
	if state == "failed" && action == "start" {
		log = c.tail(started)
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.job.State, c.job.Output, c.job.Log, c.job.Finished = state, clean(out), clean(log), c.now()
}

func execRunner(ctx context.Context, name string, args ...string) (string, error) {
	cmd := exec.CommandContext(ctx, name, args...)
	var buf bytes.Buffer
	cmd.Stdout, cmd.Stderr = &buf, &buf
	cmd.WaitDelay = 5 * time.Second
	err := cmd.Run()
	return buf.String(), err
}

// defaultLogFile returns where `tona start` writes server.log on non-systemd platforms (matches engine/update/config.cpp
// state_dir() + "/server.log").
func defaultLogFile(goos string, getenv func(string) string) string {
	if goos == "windows" {
		if app := getenv("LOCALAPPDATA"); app != "" {
			return filepath.Join(app, "tona", "state", "server.log")
		}
	}
	if xdg := getenv("XDG_STATE_HOME"); xdg != "" {
		return filepath.Join(xdg, "tona", "server.log")
	}
	if home := getenv("HOME"); home != "" {
		return filepath.Join(home, ".local", "state", "tona", "server.log")
	}
	return ""
}

// tail returns the last lines of the engine log: the file given at start, else the journal of the user service on
// Linux since the job began, else Tona's default server.log on macOS/Windows.
func (c *Controller) tail(since time.Time) string {
	if c.logFile != "" {
		return fileTail(c.logFile)
	}
	goos := c.goos
	if goos == "" {
		goos = runtime.GOOS
	}
	if goos != "linux" {
		getenv := c.getenv
		if getenv == nil {
			getenv = os.Getenv
		}
		if p := defaultLogFile(goos, getenv); p != "" {
			return fileTail(p)
		}
		return ""
	}
	ctx, cancel := context.WithTimeout(c.ctx, 10*time.Second)
	defer cancel()
	out, _ := c.run(ctx, "journalctl", "--user", "-u", journalUnit, "--since", fmt.Sprintf("@%d", since.Unix()),
		"-n", fmt.Sprint(logLines), "--no-pager", "-o", "cat")
	return out
}

func fileTail(path string) string {
	f, err := os.Open(path)
	if err != nil {
		return ""
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil || !info.Mode().IsRegular() {
		return ""
	}
	start := max(0, info.Size()-maxOutput)
	if _, err := f.Seek(start, io.SeekStart); err != nil {
		return ""
	}
	data, _ := io.ReadAll(io.LimitReader(f, maxOutput))
	return lastLines(string(data))
}

func lastLines(s string) string {
	lines := strings.Split(strings.TrimRight(s, "\n"), "\n")
	return strings.Join(lines[max(0, len(lines)-logLines):], "\n")
}

// clean makes program output safe to show: valid UTF-8, no control characters but newline and tab, the last 4 KiB,
// the last lines only.
func clean(s string) string {
	if len(s) > maxOutput {
		s = s[len(s)-maxOutput:]
	}
	s = strings.ToValidUTF8(s, "?")
	s = strings.Map(func(r rune) rune {
		if r == '\n' || r == '\t' || (r >= ' ' && r != 0x7f && r != utf8.RuneError && !(r >= 0x80 && r < 0xa0)) {
			return r
		}
		return -1
	}, s)
	return strings.TrimSpace(lastLines(s))
}
