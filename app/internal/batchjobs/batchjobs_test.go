// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package batchjobs

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/engine"
)

type fileFingerprint struct {
	modTime time.Time
	sha256  string
}

func snapshotDir(t *testing.T, dir string) map[string]fileFingerprint {
	t.Helper()
	out := map[string]fileFingerprint{}
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatalf("read dir: %v", err)
	}
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		p := filepath.Join(dir, e.Name())
		info, err := os.Stat(p)
		if err != nil {
			t.Fatalf("stat %s: %v", p, err)
		}
		raw, err := os.ReadFile(p)
		if err != nil {
			t.Fatalf("read %s: %v", p, err)
		}
		sum := sha256.Sum256(raw)
		out[e.Name()] = fileFingerprint{modTime: info.ModTime(), sha256: hex.EncodeToString(sum[:])}
	}
	return out
}

func assertDirUnchanged(t *testing.T, dir string, before map[string]fileFingerprint) {
	t.Helper()
	after := snapshotDir(t, dir)
	if len(after) != len(before) {
		t.Fatalf("file count changed: before=%d after=%d", len(before), len(after))
	}
	for name, b := range before {
		a, ok := after[name]
		if !ok {
			t.Fatalf("original file missing: %s", name)
		}
		if !a.modTime.Equal(b.modTime) || a.sha256 != b.sha256 {
			t.Fatalf("original file modified: %s", name)
		}
	}
}

func writeSampleInvoices(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	files := map[string]string{
		"01-clean.txt":    "From: Acme Tools GmbH\nDate: 2026-11-01\nDue: 2026-11-15\nTotal: 149.90 EUR\nIBAN: DE89370400440532013000\n",
		"02-mismatch.txt": "From: Beta Supply\nDate: 2026-11-02\nItem A  40.00\nItem B  50.00\nTotal: 120.00 EUR\n",
		"03-nototal.txt":  "From: Gamma Studio\nDate: 2026-11-03\nConsulting memo without an invoice total.\n",
		"04-clean.txt":    "From: Delta Cloud\nDate: 2026-11-04\nTotal: 89.00 EUR\n",
		"05-clean.txt":    "From: Epsilon Hosting\nDate: 2026-11-05\nTotal: 42.50 EUR\n",
	}
	for name, body := range files {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o600); err != nil {
			t.Fatalf("write %s: %v", name, err)
		}
	}
	return dir
}

func TestPreviewThreeSamplesAndReadOnly(t *testing.T) {
	dir := writeSampleInvoices(t)
	before := snapshotDir(t, dir)

	proc := &Processor{}
	res, err := proc.Preview(context.Background(), PreviewRequest{
		Folder: dir,
		Task:   TaskExtractInvoices,
	})
	if err != nil {
		t.Fatalf("preview: %v", err)
	}
	if res.TotalMatched != 5 || res.SampledCount != 3 || len(res.Samples) != 3 {
		t.Fatalf("unexpected counts: %+v", res)
	}
	if res.EstimatedSeconds <= 0 {
		t.Fatalf("expected positive estimate, got %v", res.EstimatedSeconds)
	}
	if res.Samples[0].Status != ItemDone {
		t.Fatalf("sample 0 want done, got %+v", res.Samples[0])
	}
	if res.Samples[1].Status != ItemNeedsReview || res.Samples[1].UncertaintyReason != "sum_mismatch" {
		t.Fatalf("sample 1 want sum_mismatch, got %+v", res.Samples[1])
	}
	if res.Samples[2].Status != ItemNeedsReview || res.Samples[2].UncertaintyReason != "missing_total" {
		t.Fatalf("sample 2 want missing_total, got %+v", res.Samples[2])
	}
	if res.NeedsReviewCount != 2 {
		t.Fatalf("want 2 needs_review samples, got %d", res.NeedsReviewCount)
	}
	assertDirUnchanged(t, dir, before)
}

func TestScanRejectsTraversalAndEscapingSymlink(t *testing.T) {
	if _, err := ValidateFolder(""); err == nil {
		t.Fatal("expected error for empty folder")
	}
	if _, err := ValidateFolder("/tmp/../etc"); err == nil {
		t.Fatal("expected error for .. segment")
	}
	if _, err := ValidateFolder("/tmp/bad\x00path"); err == nil {
		t.Fatal("expected error for NUL byte")
	}

	root := t.TempDir()
	outside := t.TempDir()
	if err := os.WriteFile(filepath.Join(outside, "secret.txt"), []byte("secret"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "ok.txt"), []byte("Total: 10.00 EUR"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(filepath.Join(outside, "secret.txt"), filepath.Join(root, "escape.txt")); err != nil {
		t.Skipf("symlink unsupported: %v", err)
	}
	realRoot, files, err := ScanFolder(root, TaskExtractInvoices)
	if err != nil {
		t.Fatalf("scan: %v", err)
	}
	if len(files) != 1 || files[0].RelPath != "ok.txt" {
		t.Fatalf("expected only ok.txt, got %+v", files)
	}
	if _, err := ReadFileSafe(realRoot, "../outside/secret.txt", MaxDocFileBytes); err == nil {
		t.Fatal("expected ReadFileSafe to reject .. path")
	}
	if _, err := ReadFileSafe(realRoot, "escape.txt", MaxDocFileBytes); err == nil {
		t.Fatal("expected ReadFileSafe to reject escaping symlink")
	}
}

func mustOpenStore(t *testing.T, dbPath string) *Store {
	t.Helper()
	st, err := Open(dbPath)
	if err != nil {
		t.Fatalf("open %s: %v", dbPath, err)
	}
	return st
}

func drainRunner(r *Runner) {
	for range 12 {
		if !r.Step(context.Background()) {
			return
		}
	}
}

func TestPersistenceAndRestartResume(t *testing.T) {
	dir := writeSampleInvoices(t)
	before := snapshotDir(t, dir)
	dbPath := filepath.Join(t.TempDir(), "batch-jobs.db")

	st := mustOpenStore(t, dbPath)
	defer st.Close()
	info, err := os.Stat(dbPath)
	if err != nil || (runtime.GOOS != "windows" && info.Mode().Perm() != 0o600) {
		t.Fatalf("db perms want 0600, err=%v info=%v", err, info)
	}
	job, err := st.CreateJob(CreateRequest{Folder: dir, Task: TaskExtractInvoices, ScheduleMode: ScheduleNow})
	if err != nil {
		t.Fatalf("create: %v", err)
	}
	runner := NewRunner(st, &Processor{}, nil, nil)
	if !runner.Step(context.Background()) {
		t.Fatal("expected first step to process an item")
	}
	// Simulate an interrupted in-flight item before process exit.
	if _, ok, err := st.claimNextItem(job.ID); err != nil || !ok {
		t.Fatalf("claim interrupted item: ok=%v err=%v", ok, err)
	}
	_ = st.Close()

	st2 := mustOpenStore(t, dbPath)
	defer st2.Close()
	if err := st2.ResumeOnStartup(); err != nil {
		t.Fatalf("resume on startup: %v", err)
	}
	drainRunner(NewRunner(st2, &Processor{}, nil, nil))

	final, err := st2.GetJob(job.ID)
	if err != nil || final.State != StateDone || final.DoneFiles != 3 || final.ReviewFiles != 2 {
		t.Fatalf("unexpected final job: %+v err=%v", final, err)
	}
	reviewItems, err := st2.ListItems(job.ID, ItemNeedsReview)
	if err != nil || len(reviewItems) != 2 {
		t.Fatalf("want 2 review items, got %d err=%v", len(reviewItems), err)
	}
	assertDirUnchanged(t, dir, before)
}

type busyMockEngine struct {
	srv          *httptest.Server
	codingActive atomic.Bool
	bgHeaderSeen atomic.Bool
	mu           sync.Mutex
	registered   int
	cancelled    int
}

func startBusyMockEngine(t *testing.T) *busyMockEngine {
	t.Helper()
	m := &busyMockEngine{}
	m.srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("X-Tona-Priority") == "background" {
			m.bgHeaderSeen.Store(true)
		}
		switch {
		case r.Method == http.MethodGet && r.URL.Path == "/status":
			_ = json.NewEncoder(w).Encode(map[string]any{"status": "ok", "coding_active": m.codingActive.Load()})
		case r.Method == http.MethodPost && r.URL.Path == "/tona/v1/jobs":
			m.mu.Lock()
			m.registered++
			m.mu.Unlock()
			w.WriteHeader(http.StatusCreated)
			_ = json.NewEncoder(w).Encode(map[string]any{"api_version": "1", "job": map[string]any{"id": "job_eng_1", "status": "queued"}})
		case r.Method == http.MethodDelete && r.URL.Path == "/tona/v1/jobs/job_eng_1":
			m.mu.Lock()
			m.cancelled++
			m.mu.Unlock()
			_ = json.NewEncoder(w).Encode(map[string]any{"api_version": "1", "job": map[string]any{"id": "job_eng_1", "status": "cancelled"}})
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(m.srv.Close)
	return m
}

func TestRunnerAutoPauseBusyAndEngineJobs(t *testing.T) {
	dir := writeSampleInvoices(t)
	mock := startBusyMockEngine(t)
	st := mustOpenStore(t, filepath.Join(t.TempDir(), "batch.db"))
	defer st.Close()
	job, err := st.CreateJob(CreateRequest{Folder: dir, Task: TaskExtractInvoices, ScheduleMode: ScheduleWhenIdle})
	if err != nil {
		t.Fatal(err)
	}
	eng, err := engine.New(mock.srv.URL, "test-model")
	if err != nil {
		t.Fatal(err)
	}
	var foregroundBusy atomic.Bool
	runner := NewRunner(st, &Processor{Engine: eng}, eng, func(context.Context) (bool, string) {
		if foregroundBusy.Load() {
			return true, "Paused while you chat"
		}
		return false, ""
	})

	foregroundBusy.Store(true)
	if runner.Step(context.Background()) {
		t.Fatal("should not process item while foreground chat is busy")
	}
	if j, _ := st.GetJob(job.ID); j.State != StatePausedBusy || j.PauseReason != "Paused while you chat" {
		t.Fatalf("want paused_busy (chat), got %+v", j)
	}

	foregroundBusy.Store(false)
	mock.codingActive.Store(true)
	if runner.Step(context.Background()) {
		t.Fatal("should not process item while coding agent is active")
	}
	if j, _ := st.GetJob(job.ID); j.State != StatePausedBusy || j.PauseReason != "Paused while coding agent is active" {
		t.Fatalf("want paused_busy (coding), got %+v", j)
	}

	mock.codingActive.Store(false)
	drainRunner(runner)
	if j, _ := st.GetJob(job.ID); j.State != StateDone {
		t.Fatalf("expected auto-resume to done, got %+v", j)
	}
	if !mock.bgHeaderSeen.Load() {
		t.Fatal("expected X-Tona-Priority: background header on engine job calls")
	}
	mock.mu.Lock()
	defer mock.mu.Unlock()
	if mock.registered != 1 || mock.cancelled != 1 {
		t.Fatalf("expected 1 register and 1 cancel, got reg=%d cancel=%d", mock.registered, mock.cancelled)
	}
}

func TestRunnerOvernightWindow(t *testing.T) {
	day := time.Date(2026, 12, 8, 14, 0, 0, 0, time.Local)
	late := time.Date(2026, 12, 8, 23, 30, 0, 0, time.Local)
	early := time.Date(2026, 12, 9, 2, 15, 0, 0, time.Local)
	if InOvernightWindow(day, 22, 7) || !InOvernightWindow(late, 22, 7) || !InOvernightWindow(early, 22, 7) {
		t.Fatal("InOvernightWindow wrap-around failed")
	}

	dir := t.TempDir()
	_ = os.WriteFile(filepath.Join(dir, "inv.txt"), []byte("From: Night Corp\nTotal: 50.00 EUR\n"), 0o600)
	st, err := Open(filepath.Join(t.TempDir(), "batch.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	job, err := st.CreateJob(CreateRequest{Folder: dir, Task: TaskExtractInvoices, ScheduleMode: ScheduleOvernight})
	if err != nil {
		t.Fatal(err)
	}
	now := day
	runner := NewRunner(st, &Processor{}, nil, nil)
	runner.Now = func() time.Time { return now }

	if runner.Step(context.Background()) {
		t.Fatal("should wait outside overnight window")
	}
	j, _ := st.GetJob(job.ID)
	if j.State != StateWaitingWindow {
		t.Fatalf("want waiting_window, got %s", j.State)
	}
	now = late
	if !runner.Step(context.Background()) {
		t.Fatal("expected overnight step to run at 23:30")
	}
	j, _ = st.GetJob(job.ID)
	if j.State != StateDone {
		t.Fatalf("want done, got %s", j.State)
	}
}

func TestManualPauseResumeCancelAndDelete(t *testing.T) {
	dir := writeSampleInvoices(t)
	st := mustOpenStore(t, filepath.Join(t.TempDir(), "batch.db"))
	defer st.Close()
	job, err := st.CreateJob(CreateRequest{Folder: dir, Task: TaskExtractInvoices, ScheduleMode: ScheduleNow})
	if err != nil {
		t.Fatal(err)
	}
	runner := NewRunner(st, &Processor{}, nil, nil)

	if paused, err := st.Pause(job.ID); err != nil || paused.State != StatePaused {
		t.Fatalf("pause failed: %+v err=%v", paused, err)
	}
	if runner.Step(context.Background()) {
		t.Fatal("paused job should not run")
	}
	if resumed, err := st.Resume(job.ID); err != nil || resumed.State != StateQueued {
		t.Fatalf("resume failed: %+v err=%v", resumed, err)
	}
	if !runner.Step(context.Background()) {
		t.Fatal("expected 1st item after resume")
	}
	if cancelled, err := st.Cancel(job.ID); err != nil || cancelled.State != StateCancelled || cancelled.SkippedFiles != 4 {
		t.Fatalf("cancel failed: %+v err=%v", cancelled, err)
	}
	if err := st.DeleteJob(job.ID); err != nil {
		t.Fatalf("delete: %v", err)
	}
	if _, err := st.GetJob(job.ID); err != ErrNotFound {
		t.Fatalf("want ErrNotFound after delete, got %v", err)
	}
}

func TestRetryFlaggedItems(t *testing.T) {
	dir := writeSampleInvoices(t)
	st := mustOpenStore(t, filepath.Join(t.TempDir(), "batch.db"))
	defer st.Close()
	job, err := st.CreateJob(CreateRequest{Folder: dir, Task: TaskExtractInvoices, ScheduleMode: ScheduleNow})
	if err != nil {
		t.Fatal(err)
	}
	drainRunner(NewRunner(st, &Processor{}, nil, nil))
	retried, err := st.RetryFailed(job.ID)
	if err != nil || retried.State != StateQueued || retried.ReviewFiles != 0 {
		t.Fatalf("retry failed: %+v err=%v", retried, err)
	}
}

// stubOCR reads every page as one text block.
type stubOCR struct{ text string }

func (s stubOCR) OCRPage(context.Context, string, []byte, int) (*engine.OCRResult, error) {
	return &engine.OCRResult{Blocks: []engine.OCRBlock{{Type: "text", BBox: [4]float64{0.1, 0.1, 0.9, 0.2}, Content: s.text}}}, nil
}

func TestAllFourTasks(t *testing.T) {
	var audioBG, chatBG atomic.Bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/audio/transcriptions":
			audioBG.Store(r.Header.Get("X-Tona-Priority") == "background")
			_ = json.NewEncoder(w).Encode(map[string]any{"text": "Hello from weekly standup."})
		case "/v1/chat/completions":
			chatBG.Store(r.Header.Get("X-Tona-Priority") == "background")
			var req struct {
				Messages []struct {
					Role    string `json:"role"`
					Content string `json:"content"`
				} `json:"messages"`
			}
			_ = json.NewDecoder(r.Body).Decode(&req)
			if len(req.Messages) > 0 && strings.Contains(strings.ToLower(req.Messages[0].Content), "untrusted") {
				t.Errorf("batch summarize system prompt must not contain literal 'untrusted': %q", req.Messages[0].Content)
			}
			_ = json.NewEncoder(w).Encode(map[string]any{
				"choices": []map[string]any{{"message": map[string]any{"content": "Summary note.\nTags: ops, finance"}}},
			})
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()
	eng, err := engine.New(srv.URL, "test-model")
	if err != nil {
		t.Fatal(err)
	}

	dir := t.TempDir()
	_ = os.WriteFile(filepath.Join(dir, "scan.png"), []byte{0x89, 'P', 'N', 'G'}, 0o600)
	_ = os.WriteFile(filepath.Join(dir, "call.wav"), []byte("RIFF0000WAVE"), 0o600)
	_ = os.WriteFile(filepath.Join(dir, "memo.md"), []byte("# Q4 Budget\nOperating costs stayed flat."), 0o600)

	ocrProc := &Processor{OCR: stubOCR{text: "Scanned receipt total 19.95 EUR"}}
	if oc := ocrProc.ProcessFile(context.Background(), dir, "scan.png", TaskOCRScans, ""); oc.Status != ItemDone {
		t.Fatalf("ocr_scans want done, got %+v", oc)
	}
	noOCR := &Processor{}
	if oc := noOCR.ProcessFile(context.Background(), dir, "scan.png", TaskOCRScans, ""); oc.Status != ItemNeedsReview || oc.UncertaintyReason != "ocr_model_unloaded" {
		t.Fatalf("ocr_scans degraded want ocr_model_unloaded, got %+v", oc)
	}

	engProc := &Processor{Engine: eng}
	if oc := engProc.ProcessFile(context.Background(), dir, "call.wav", TaskTranscribeAudio, ""); oc.Status != ItemDone || !audioBG.Load() {
		t.Fatalf("transcribe_audio failed: %+v bg=%v", oc, audioBG.Load())
	}
	if oc := engProc.ProcessFile(context.Background(), dir, "memo.md", TaskTagSummarize, ""); oc.Status != ItemDone || !chatBG.Load() {
		t.Fatalf("tag_summarize failed: %+v bg=%v", oc, chatBG.Load())
	}
}
