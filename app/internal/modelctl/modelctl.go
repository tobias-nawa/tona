// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Package modelctl installs models for the app. Like enginectl it runs one fixed program, the `tona` command of the
// installation, and never lets the browser reach a command line: the program is fixed, the arguments are `models
// --json` (the list) and `models get <id> --json [--yes]`, and <id> is a model that tona itself just listed as
// "to_download", never text from the browser. A download is asked in two steps: the first run only shows the licence
// and size ("needs_confirm"), the second, with confirm, downloads. One job at a time.
package modelctl

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os/exec"
	"regexp"
	"runtime"
	"strings"
	"sync"
	"syscall"
	"time"
	"unicode/utf8"
)

const (
	maxList  = 1 << 20 // bytes of `tona models --json`
	maxLine  = 64 << 10
	maxShown = 400 // characters of a progress line or message shown to the user
	// previewLimit: showing the licence reads a local list and asks nothing from the network.
	previewLimit = 2 * time.Minute
	// downloadLimit only guards against a hang: how long a model takes depends on the user's connection (55 GB over a
	// slow line is hours); the engine's own stall detection ends a dead transfer sooner.
	downloadLimit = 12 * time.Hour
	// confirmWindow: how long a shown licence may be confirmed. Later the user looks at it again.
	confirmWindow = 15 * time.Minute
	// listCacheTTL avoids forking `tona models --json` repeatedly during bursts of /api/models requests.
	listCacheTTL = 5 * time.Second
)

var (
	// ErrBusy is returned while an earlier job is still running.
	ErrBusy = errors.New("another model job is running")
	// ErrID is returned for text that is no model id.
	ErrID = errors.New("not a model id")
	// ErrLicenceFirst is returned for a download whose licence was not shown: the last job for this model must have
	// ended in needs_confirm not longer than confirmWindow ago.
	ErrLicenceFirst = errors.New("the licence was not shown for this model")
	// ErrLicenceChanged is returned when the licence or size now differs from what the user was shown.
	ErrLicenceChanged = errors.New("the licence or size changed since it was shown")
	// ErrUnknown is returned for a model that tona does not list as still to download.
	ErrUnknown = errors.New("no such model to download")
)

// A model id of the offer data: letters, digits and . _ -, starting with a letter or digit (never an option).
var idPattern = regexp.MustCompile(`^[a-z0-9][a-z0-9._-]{0,79}$`)

// ValidID reports whether s matches the allowed model identifier syntax.
func ValidID(s string) bool { return idPattern.MatchString(s) }

// Model is one row of `tona models --json` that the app shows.
type Model struct {
	ID             string   `json:"id"`
	Name           string   `json:"name"`
	State          string   `json:"state"` // loaded, installed, to_download
	SizeGB         float64  `json:"size_gb"`
	Tasks          []string `json:"tasks,omitempty"`
	DecodeTokS     float64  `json:"decode_tok_s,omitempty"`
	DecodeTokSHigh float64  `json:"decode_tok_s_high,omitempty"`
	SpeedBasis     string   `json:"speed_basis,omitempty"`
	Strong         []string `json:"strong,omitempty"`
	// Fits is false when the model is larger than the memory of this machine; absent when tona does not say.
	Fits *bool `json:"fits,omitempty"`
	// PartialBytes is what a download that stopped has already fetched (0 when none or complete).
	PartialBytes int64 `json:"partial_bytes,omitempty"`
}

// Chat reports whether the model answers chat messages. The catalog names what a model is for (`tasks`); a model whose
// tasks are all speech tasks has no chat template and must not be offered in the composer. A row without tasks is
// unknown and stays.
func (m Model) Chat() bool {
	if len(m.Tasks) == 0 {
		return true
	}
	for _, t := range m.Tasks {
		if t != "transcription" {
			return true
		}
	}
	return false
}

// Licence is what tona reports before a download.
type Licence struct {
	Name      string `json:"name"`
	URL       string `json:"url"`
	Condition string `json:"condition,omitempty"`
}

// Job is the state of the last model job. State is running, needs_confirm, ok or failed.
type Job struct {
	ID       string    `json:"id"`
	Action   string    `json:"action,omitempty"` // "" (install/preview) or "use"
	State    string    `json:"state"`
	Confirm  bool      `json:"confirm"` // true: this run downloads
	SizeGB   float64   `json:"size_gb,omitempty"`
	Licence  *Licence  `json:"licence,omitempty"`
	Line     string    `json:"line,omitempty"` // the last progress line
	Message  string    `json:"message,omitempty"`
	Started  time.Time `json:"started"`
	Finished time.Time `json:"finished,omitzero"`
}

// Runner runs a program and returns its output; Streamer calls line for each output line until the program ends.
// Tests replace both.
type (
	Runner   func(ctx context.Context, name string, args ...string) ([]byte, error)
	Streamer func(ctx context.Context, line func([]byte), name string, args ...string) error
)

// Controller runs at most one job at a time.
type Controller struct {
	bin      string
	run      Runner
	stream   Streamer
	ctx      context.Context
	cancel   context.CancelFunc
	wg       sync.WaitGroup
	mu       sync.Mutex
	job      *Job
	now      func() time.Time
	cacheTTL time.Duration
	cached   []Model
	cachedAt time.Time
	cacheGen uint64
}

// New returns a controller for the given tona program (the one enginectl found and checked).
func New(bin string) *Controller {
	ctx, cancel := context.WithCancel(context.Background())
	return &Controller{bin: bin, run: execRunner, stream: execStreamer, ctx: ctx, cancel: cancel,
		now: func() time.Time { return time.Now().UTC() }, cacheTTL: listCacheTTL}
}

// Close ends a running job and waits for it.
func (c *Controller) Close() {
	c.cancel()
	c.wg.Wait()
}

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

// List asks tona for the models on offer. Models that are only announced ("coming") are left out.
// Results are cached briefly to avoid spawning `tona models --json` repeatedly on rapid refreshes.
func (c *Controller) List(ctx context.Context) ([]Model, error) {
	c.mu.Lock()
	if c.cacheTTL > 0 && !c.cachedAt.IsZero() && c.now().Sub(c.cachedAt) < c.cacheTTL {
		out := cloneModels(c.cached)
		c.mu.Unlock()
		return out, nil
	}
	gen := c.cacheGen
	c.mu.Unlock()

	ctx, cancel := context.WithTimeout(ctx, previewLimit)
	defer cancel()
	out, err := c.run(ctx, c.bin, "models", "--json")
	if err != nil {
		return nil, fmt.Errorf("tona models: %w", err)
	}
	var all []Model
	if err := json.Unmarshal(out, &all); err != nil {
		return nil, errors.New("tona models: the answer is not a list")
	}
	var models []Model
	for _, m := range all {
		if m.State != "coming" && idPattern.MatchString(m.ID) {
			m.Name = clean(m.Name)
			m.SpeedBasis = clean(m.SpeedBasis)
			m.Tasks = cleanSlice(m.Tasks)
			m.Strong = cleanSlice(m.Strong)
			models = append(models, m)
		}
	}
	c.mu.Lock()
	if c.cacheTTL > 0 && c.cacheGen == gen {
		c.cached = cloneModels(models)
		c.cachedAt = c.now()
	}
	c.mu.Unlock()
	return models, nil
}

// InvalidateCache clears any cached `tona models --json` result so the next List fetches fresh state.
func (c *Controller) InvalidateCache() {
	c.mu.Lock()
	c.invalidateListCacheLocked()
	c.mu.Unlock()
}

func (c *Controller) invalidateListCacheLocked() {
	c.cacheGen++
	c.cached = nil
	c.cachedAt = time.Time{}
}

func cloneModels(in []Model) []Model {
	if len(in) == 0 {
		return nil
	}
	out := make([]Model, len(in))
	for i, m := range in {
		if len(m.Tasks) > 0 {
			m.Tasks = append([]string(nil), m.Tasks...)
		}
		if len(m.Strong) > 0 {
			m.Strong = append([]string(nil), m.Strong...)
		}
		out[i] = m
	}
	return out
}

// RecommendMissing returns the recommended model to download for task (or any task when task is empty),
// or false when a matching model is already installed or loaded. A download that stopped half-way comes first (it is
// the user's own choice); otherwise the first model in the offer's order that fits this machine.
func RecommendMissing(models []Model, task string) (Model, bool) {
	var first, partial *Model
	for i := range models {
		m := &models[i]
		if task != "" && !hasTask(m.Tasks, task) {
			continue
		}
		if m.State == "installed" || m.State == "loaded" {
			return Model{}, false
		}
		if m.State != "to_download" {
			continue
		}
		if m.PartialBytes > 0 && (partial == nil || m.PartialBytes > partial.PartialBytes) {
			partial = m
		}
		if first == nil && (m.Fits == nil || *m.Fits) {
			first = m
		}
	}
	if partial != nil {
		return *partial, true
	}
	if first == nil {
		return Model{}, false
	}
	return *first, true
}

func hasTask(tasks []string, want string) bool {
	for _, t := range tasks {
		if t == want {
			return true
		}
	}
	return false
}

func cleanSlice(in []string) []string {
	if len(in) == 0 {
		return nil
	}
	out := make([]string, 0, len(in))
	for _, s := range in {
		if c := clean(s); c != "" {
			out = append(out, c)
		}
	}
	return out
}

// Begin starts the job for model id in the background and returns at once. Without confirm the job only fetches the
// licence and ends in needs_confirm; with confirm it downloads.
func (c *Controller) Begin(ctx context.Context, id string, confirm bool) (Job, error) {
	if !idPattern.MatchString(id) {
		return Job{}, ErrID
	}
	models, err := c.List(ctx)
	if err != nil {
		return Job{}, err
	}
	known := false
	for _, m := range models {
		known = known || (m.ID == id && m.State == "to_download")
	}
	if !known {
		return Job{}, ErrUnknown
	}
	if c.Job() != nil && c.Job().State == "running" {
		return Job{}, ErrBusy
	}
	if confirm {
		if err := c.checkShown(ctx, id); err != nil {
			return Job{}, err
		}
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.job != nil && c.job.State == "running" {
		return Job{}, ErrBusy
	}
	job := &Job{ID: id, State: "running", Confirm: confirm, Started: c.now()}
	c.job = job
	j := *job
	c.wg.Add(1)
	go c.work(job, id, confirm)
	return j, nil
}

// checkShown makes the licence step binding on the server: a download needs a preview of the same model that ended in
// needs_confirm shortly before, and a fresh preview must still show the same licence and size.
func (c *Controller) checkShown(ctx context.Context, id string) error {
	c.mu.Lock()
	last := c.job
	var shown *Job
	if last != nil {
		cp := *last
		shown = &cp
	}
	c.mu.Unlock()
	if shown == nil || shown.ID != id || shown.State != "needs_confirm" || shown.Licence == nil ||
		c.now().Sub(shown.Finished) > confirmWindow {
		return ErrLicenceFirst
	}
	now := Job{}
	ctx, cancel := context.WithTimeout(ctx, previewLimit)
	defer cancel()
	err := c.stream(ctx, func(line []byte) { applyEvent(&now, line) }, c.bin, "models", "get", id, "--json")
	if now.State != "needs_confirm" || now.Licence == nil {
		if err != nil {
			return err
		}
		return ErrLicenceChanged
	}
	if *now.Licence != *shown.Licence || now.SizeGB != shown.SizeGB {
		return ErrLicenceChanged
	}
	return nil
}

func (c *Controller) work(job *Job, id string, confirm bool) {
	defer c.wg.Done()
	limit := previewLimit
	args := []string{"models", "get", id, "--json"}
	if confirm {
		limit = downloadLimit
		args = append(args, "--yes")
	}
	ctx, cancel := context.WithTimeout(c.ctx, limit)
	defer cancel()
	var terminal Job
	err := c.stream(ctx, func(line []byte) { c.applyLine(job, &terminal, line) }, c.bin, args...)
	c.finishJob(job, &terminal, confirm, ctx.Err(), err)
}

// applyLine copies live progress fields onto job and holds terminal state until the subprocess exits so callers never
// observe needs_confirm or ok before Finished and cache invalidation are recorded.
func (c *Controller) applyLine(job, terminal *Job, line []byte) {
	applyEvent(terminal, line)
	c.mu.Lock()
	job.SizeGB = terminal.SizeGB
	job.Licence = terminal.Licence
	job.Line = terminal.Line
	c.mu.Unlock()
}

func (c *Controller) finishJob(job, terminal *Job, confirm bool, ctxErr, runErr error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if terminal.State != "" {
		job.State, job.Message = terminal.State, terminal.Message
	} else { // the program ended without a result
		job.State, job.Message = "failed", "tona ended without an answer."
		if ctxErr != nil {
			job.Message = "tona took too long and was ended."
		} else if runErr != nil {
			job.Message = clean(runErr.Error())
		}
	}
	if confirm || job.State == "ok" {
		c.invalidateListCacheLocked()
	}
	job.Finished = c.now()
}

// applyEvent: unknown events and lines that are no JSON are ignored.
func applyEvent(j *Job, line []byte) {
	var ev struct {
		Event   string   `json:"event"`
		SizeGB  float64  `json:"size_gb"`
		Licence *Licence `json:"licence"`
		Line    string   `json:"line"`
		Message string   `json:"message"`
	}
	if json.Unmarshal(line, &ev) != nil {
		return
	}
	switch ev.Event {
	case "licence":
		j.SizeGB = ev.SizeGB
		if ev.Licence != nil {
			j.Licence = &Licence{clean(ev.Licence.Name), clean(ev.Licence.URL), clean(ev.Licence.Condition)}
		}
	case "progress":
		j.Line = clean(ev.Line)
	case "needs_confirm":
		j.State = "needs_confirm"
	case "done":
		j.State = "ok"
	case "error":
		j.State, j.Message = "failed", clean(ev.Message)
	}
}

func execRunner(ctx context.Context, name string, args ...string) ([]byte, error) {
	cmd := exec.CommandContext(ctx, name, args...)
	var buf limited
	cmd.Stdout = &buf
	cmd.WaitDelay = 5 * time.Second
	if err := cmd.Run(); err != nil {
		return nil, err
	}
	if buf.over {
		return nil, errors.New("the answer is too long")
	}
	return buf.b.Bytes(), nil
}

// limited keeps the first maxList bytes and notes when there were more.
type limited struct {
	b    bytes.Buffer
	over bool
}

func (l *limited) Write(p []byte) (int, error) {
	if room := maxList - l.b.Len(); len(p) > room {
		l.over = true
		p = p[:room]
	}
	l.b.Write(p)
	return len(p), nil
}

func execStreamer(ctx context.Context, line func([]byte), name string, args ...string) error {
	cmd := exec.CommandContext(ctx, name, args...)
	if runtime.GOOS != "windows" {
		// Ask the download to stop at its next chunk and say that the partial file stays; the kill follows after
		// WaitDelay. (Windows has no such signal for another process: it is killed there, the partial file stays too.)
		cmd.Cancel = func() error { return cmd.Process.Signal(syscall.SIGTERM) }
	}
	out, err := cmd.StdoutPipe()
	if err != nil {
		return err
	}
	cmd.WaitDelay = 5 * time.Second
	if err := cmd.Start(); err != nil {
		return err
	}
	sc := bufio.NewScanner(out)
	sc.Buffer(make([]byte, 0, 4096), maxLine)
	for sc.Scan() {
		line(sc.Bytes())
	}
	if sc.Err() != nil {
		_, _ = io.Copy(io.Discard, out) // a line over the limit: drop the rest, the program ends on its own
	}
	return cmd.Wait()
}

// clean makes text from a program safe to show: valid UTF-8, no control characters, at most maxShown characters.
func clean(s string) string {
	s = strings.ToValidUTF8(s, "?")
	s = strings.Map(func(r rune) rune {
		if r >= ' ' && r != 0x7f && r != utf8.RuneError && !(r >= 0x80 && r < 0xa0) {
			return r
		}
		return -1
	}, s)
	if r := []rune(s); len(r) > maxShown {
		s = string(r[:maxShown])
	}
	return strings.TrimSpace(s)
}
