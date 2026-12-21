// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package modelctl

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"
)

// fakeTona is a program that answers like tona's `models` commands and records its arguments.
func fakeTona(t *testing.T, rec string, getScript string) string {
	t.Helper()
	if runtime.GOOS == "windows" {
		t.Skip("shell script")
	}
	script := `#!/bin/sh
echo "$@" >> ` + rec + `
case "$1 $2" in
"models --json") echo '[{"id":"bolt-24gb","name":"Bolt","state":"to_download","size_gb":41},` +
		`{"id":"coder","name":"Coder","state":"installed","size_gb":55},` +
		`{"id":"-rf","name":"bad","state":"to_download"},{"name":"Soon","state":"coming"}]';;
"models get") ` + getScript + `;;
esac
`
	p := filepath.Join(t.TempDir(), "tona")
	if err := os.WriteFile(p, []byte(script), 0o700); err != nil {
		t.Fatal(err)
	}
	return p
}

const getOK = `case "$*" in
*--yes*) echo '{"event":"progress","line":"fetching bolt 50 %"}'; echo 'not json'; echo '{"event":"done","id":"bolt-24gb"}';;
*) echo '{"event":"licence","id":"bolt-24gb","size_gb":41,"licence":{"name":"MIT","url":"https://example.org/l","condition":"ok"}}'; echo '{"event":"needs_confirm"}'; exit 4;;
esac`

func wait(t *testing.T, c *Controller) Job {
	t.Helper()
	for i := 0; i < 300; i++ {
		if j := c.Job(); j != nil && j.State != "running" {
			return *j
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatal("job did not finish")
	return Job{}
}

func TestListKeepsOnlyRealModels(t *testing.T) {
	c := New(fakeTona(t, filepath.Join(t.TempDir(), "args"), getOK))
	defer c.Close()
	list, err := c.List(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if len(list) != 2 || list[0].ID != "bolt-24gb" || list[1].State != "installed" {
		t.Errorf("list: %+v", list)
	}
}

func TestTwoStepsLicenceThenDownload(t *testing.T) {
	rec := filepath.Join(t.TempDir(), "args")
	c := New(fakeTona(t, rec, getOK))
	defer c.Close()
	if _, err := c.Begin(context.Background(), "bolt-24gb", false); err != nil {
		t.Fatal(err)
	}
	j := wait(t, c)
	if j.State != "needs_confirm" || j.Licence == nil || j.Licence.Name != "MIT" || j.SizeGB != 41 {
		t.Errorf("preview: %+v", j)
	}
	if got, _ := os.ReadFile(rec); strings.Contains(string(got), "--yes") {
		t.Errorf("the preview must not download: %q", got)
	}
	if _, err := c.Begin(context.Background(), "bolt-24gb", true); err != nil {
		t.Fatal(err)
	}
	j = wait(t, c)
	if j.State != "ok" || j.Line != "fetching bolt 50 %" || !j.Confirm {
		t.Errorf("download: %+v", j)
	}
	if got, _ := os.ReadFile(rec); !strings.Contains(string(got), "models get bolt-24gb --json --yes\n") {
		t.Errorf("arguments: %q", got)
	}
}

func TestOnlyListedModelsAreFetched(t *testing.T) {
	rec := filepath.Join(t.TempDir(), "args")
	c := New(fakeTona(t, rec, getOK))
	defer c.Close()
	for id, want := range map[string]error{
		"coder": ErrUnknown, "nope": ErrUnknown, "": ErrID, "-rf": ErrID, "bolt-24gb; rm -rf /": ErrID,
		"../x": ErrID, "Bolt": ErrID, strings.Repeat("a", 81): ErrID,
	} {
		if _, err := c.Begin(context.Background(), id, true); !errors.Is(err, want) {
			t.Errorf("Begin(%q): %v, want %v", id, err, want)
		}
	}
	if got, _ := os.ReadFile(rec); strings.Contains(string(got), "models get") {
		t.Errorf("a refused id ran tona get: %q", got)
	}
}

func TestOneJobAtATimeAndFailures(t *testing.T) {
	c := New(fakeTona(t, filepath.Join(t.TempDir(), "args"), getOK))
	defer c.Close()
	release := make(chan struct{})
	c.job = shownJob(c, "bolt-24gb")
	c.stream = func(ctx context.Context, line func([]byte), name string, args ...string) error {
		if !slices.Contains(args, "--yes") {
			return previewEvents(line)
		}
		<-release
		line([]byte(`{"event":"error","message":"disk full\u0007"}`))
		return errors.New("exit status 1")
	}
	if _, err := c.Begin(context.Background(), "bolt-24gb", true); err != nil {
		t.Fatal(err)
	}
	if _, err := c.Begin(context.Background(), "bolt-24gb", true); !errors.Is(err, ErrBusy) {
		t.Errorf("second job: %v", err)
	}
	close(release)
	if j := wait(t, c); j.State != "failed" || j.Message != "disk full" {
		t.Errorf("failed job: %+v", j)
	}
	// A program that ends without a result is a failure, not a hang
	c.job = shownJob(c, "bolt-24gb")
	c.stream = func(_ context.Context, line func([]byte), _ string, args ...string) error {
		if !slices.Contains(args, "--yes") {
			return previewEvents(line)
		}
		return nil
	}
	if _, err := c.Begin(context.Background(), "bolt-24gb", true); err != nil {
		t.Fatal(err)
	}
	if j := wait(t, c); j.State != "failed" || j.Message == "" {
		t.Errorf("no answer: %+v", j)
	}
}

// shownJob is a finished preview: the licence of the fake tona was shown to the user just now.
func shownJob(c *Controller, id string) *Job {
	return &Job{ID: id, State: "needs_confirm", SizeGB: 41, Finished: c.now(),
		Licence: &Licence{Name: "MIT", URL: "https://example.org/l", Condition: "ok"}}
}

func previewEvents(line func([]byte)) error {
	line([]byte(`{"event":"licence","size_gb":41,"licence":{"name":"MIT","url":"https://example.org/l","condition":"ok"}}`))
	line([]byte(`{"event":"needs_confirm"}`))
	return nil
}

func TestDownloadNeedsTheLicenceShownFirst(t *testing.T) {
	rec := filepath.Join(t.TempDir(), "args")
	c := New(fakeTona(t, rec, getOK))
	defer c.Close()
	ctx := context.Background()
	// No preview at all
	if _, err := c.Begin(ctx, "bolt-24gb", true); !errors.Is(err, ErrLicenceFirst) {
		t.Errorf("no preview: %v", err)
	}
	// A preview of another model does not count
	c.job = shownJob(c, "other-model")
	if _, err := c.Begin(ctx, "bolt-24gb", true); !errors.Is(err, ErrLicenceFirst) {
		t.Errorf("other model: %v", err)
	}
	// A preview that ended in failure does not count
	c.job = shownJob(c, "bolt-24gb")
	c.job.State = "failed"
	if _, err := c.Begin(ctx, "bolt-24gb", true); !errors.Is(err, ErrLicenceFirst) {
		t.Errorf("failed preview: %v", err)
	}
	// An old preview does not count
	c.job = shownJob(c, "bolt-24gb")
	c.now = func() time.Time { return time.Now().Add(confirmWindow + time.Minute) }
	if _, err := c.Begin(ctx, "bolt-24gb", true); !errors.Is(err, ErrLicenceFirst) {
		t.Errorf("old preview: %v", err)
	}
	c.now = func() time.Time { return time.Now().UTC() }
	// A licence or size that is not what was shown
	c.job = shownJob(c, "bolt-24gb")
	c.job.Licence.Name = "Other"
	if _, err := c.Begin(ctx, "bolt-24gb", true); !errors.Is(err, ErrLicenceChanged) {
		t.Errorf("changed licence: %v", err)
	}
	c.job = shownJob(c, "bolt-24gb")
	c.job.SizeGB = 12
	if _, err := c.Begin(ctx, "bolt-24gb", true); !errors.Is(err, ErrLicenceChanged) {
		t.Errorf("changed size: %v", err)
	}
	if got, _ := os.ReadFile(rec); strings.Contains(string(got), "--yes") {
		t.Errorf("a refused download ran tona with --yes: %q", got)
	}
}

func TestRecommendMissing(t *testing.T) {
	models := []Model{
		{ID: "coder-iq1_m", Name: "Coder", State: "to_download", SizeGB: 41.2, Tasks: []string{"coding"}, DecodeTokS: 55, DecodeTokSHigh: 72, SpeedBasis: "measured"},
		{ID: "knowledge-8b", Name: "Knowledge", State: "installed", SizeGB: 6.4, Tasks: []string{"knowledge"}},
	}
	if m, ok := RecommendMissing(models, "coding"); !ok || m.ID != "coder-iq1_m" {
		t.Fatalf("coding task: got (%+v, %v), want coder-iq1_m", m, ok)
	}
	if _, ok := RecommendMissing(models, "knowledge"); ok {
		t.Fatal("knowledge task is installed, want missing=false")
	}
	if _, ok := RecommendMissing(models, ""); ok {
		t.Fatal("at least one model is installed, want general missing=false")
	}
	onlyMissing := []Model{models[0]}
	if m, ok := RecommendMissing(onlyMissing, ""); !ok || m.ID != "coder-iq1_m" {
		t.Fatalf("no model installed: got (%+v, %v), want coder-iq1_m", m, ok)
	}
}

func TestRecommendMissingSkipsWhatDoesNotFitAndResumes(t *testing.T) {
	no, yes := false, true
	models := []Model{
		{ID: "big", State: "to_download", SizeGB: 58, Fits: &no},
		{ID: "right", State: "to_download", SizeGB: 12, Fits: &yes},
		{ID: "unknown", State: "to_download", SizeGB: 8},
	}
	if m, ok := RecommendMissing(models, ""); !ok || m.ID != "right" {
		t.Fatalf("got (%+v, %v), want right: the first model that fits", m, ok)
	}
	models[2].PartialBytes = 3_000_000_000
	if m, ok := RecommendMissing(models, ""); !ok || m.ID != "unknown" {
		t.Fatalf("got (%+v, %v), want unknown: its download stopped half-way", m, ok)
	}
	models[0].PartialBytes = 9_000_000_000
	if m, ok := RecommendMissing(models, ""); !ok || m.ID != "big" {
		t.Fatalf("got (%+v, %v), want big: the larger stopped download", m, ok)
	}
	allTooLarge := []Model{{ID: "big", State: "to_download", Fits: &no}}
	if _, ok := RecommendMissing(allTooLarge, ""); ok {
		t.Fatal("nothing fits and nothing was started: no recommendation")
	}
}

func mustListModels(t *testing.T, c *Controller) []Model {
	t.Helper()
	got, err := c.List(context.Background())
	if err != nil {
		t.Fatalf("List: %v", err)
	}
	return got
}

func TestListCacheTTLAndInvalidation(t *testing.T) {
	c := New("fake")
	defer c.Close()
	now := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)
	c.now = func() time.Time { return now }
	calls := 0
	c.run = func(_ context.Context, _ string, args ...string) ([]byte, error) {
		if len(args) >= 2 && args[0] == "models" && args[1] == "--json" {
			calls++
			return []byte(`[{"id":"coder","name":"Coder","state":"installed","size_gb":55,"tasks":["coding"]}]`), nil
		}
		return nil, nil
	}
	first := mustListModels(t, c)
	if len(first) != 1 || calls != 1 {
		t.Fatalf("first List: len=%d calls=%d", len(first), calls)
	}
	// Mutating the returned slice must not corrupt the cache.
	first[0].Name = "mutated"
	first[0].Tasks[0] = "mutated"
	second := mustListModels(t, c)
	if calls != 1 || second[0].Name != "Coder" || second[0].Tasks[0] != "coding" {
		t.Fatalf("cached List: calls=%d got=%+v", calls, second)
	}
	// After TTL expires, List runs again.
	now = now.Add(listCacheTTL)
	mustListModels(t, c)
	if calls != 2 {
		t.Fatalf("expired List: calls=%d, want 2", calls)
	}
	// PersistUse invalidates the cache immediately.
	if err := c.PersistUse(context.Background(), "coder"); err != nil {
		t.Fatal(err)
	}
	mustListModels(t, c)
	if calls != 3 {
		t.Fatalf("post-PersistUse List: calls=%d, want 3", calls)
	}
	// Use invalidates the cache once workUse completes.
	if _, err := c.Use(context.Background(), "coder"); err != nil {
		t.Fatal(err)
	}
	wait(t, c)
	mustListModels(t, c)
	if calls != 4 {
		t.Fatalf("post-Use List: calls=%d, want 4", calls)
	}
}

func TestNeedsConfirmHoldsUntilStreamExits(t *testing.T) {
	c := New("fake")
	defer c.Close()
	c.run = func(_ context.Context, _ string, _ ...string) ([]byte, error) {
		return []byte(`[{"id":"bolt-24gb","name":"Bolt","state":"to_download","size_gb":41}]`), nil
	}
	emitted := make(chan struct{})
	release := make(chan struct{})
	firstPreview := true
	c.stream = func(_ context.Context, line func([]byte), _ string, args ...string) error {
		if slices.Contains(args, "--yes") {
			line([]byte(`{"event":"done","id":"bolt-24gb"}`))
			return nil
		}
		_ = previewEvents(line)
		if firstPreview {
			firstPreview = false
			close(emitted)
			<-release
		}
		return nil
	}
	if _, err := c.Begin(context.Background(), "bolt-24gb", false); err != nil {
		t.Fatal(err)
	}
	<-emitted
	// Before the preview subprocess exits, the job stays running so confirm cannot race with a zero Finished time.
	if j := c.Job(); j == nil || j.State != "running" || !j.Finished.IsZero() || j.Licence == nil {
		t.Fatalf("mid-exit job: %+v, want running with licence and zero Finished", j)
	}
	if _, err := c.Begin(context.Background(), "bolt-24gb", true); !errors.Is(err, ErrBusy) {
		t.Fatalf("confirm while preview exiting: got %v, want ErrBusy", err)
	}
	close(release)
	j := wait(t, c)
	if j.State != "needs_confirm" || j.Finished.IsZero() {
		t.Fatalf("finished preview: %+v, want needs_confirm with non-zero Finished", j)
	}
	if _, err := c.Begin(context.Background(), "bolt-24gb", true); err != nil {
		t.Fatalf("confirm immediately after needs_confirm: %v", err)
	}
	if j = wait(t, c); j.State != "ok" || j.Finished.IsZero() {
		t.Fatalf("download after confirm: %+v, want ok with non-zero Finished", j)
	}
}

// Closing the app ends a running download with a stop request first, so the program can say that the partial file
// stays; the kill comes only after the grace time.
func TestExecStreamerAsksTheProgramToStopBeforeKilling(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("another process is killed on Windows")
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	lines := make(chan string, 8)
	done := make(chan error, 1)
	script := `trap 'echo stopped; exit 0' TERM; echo ready; while :; do sleep 0.05; done`
	go func() {
		done <- execStreamer(ctx, func(b []byte) { lines <- string(b) }, "sh", "-c", script)
	}()
	select {
	case l := <-lines:
		if l != "ready" {
			t.Fatalf("first line %q", l)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("the program did not start")
	}
	cancel()
	select {
	case <-done:
	case <-time.After(10 * time.Second):
		t.Fatal("the program was not ended")
	}
	if l := <-lines; l != "stopped" {
		t.Fatalf("the program got no stop request, last line %q", l)
	}
}
