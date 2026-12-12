// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package schedule

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/migrate"
	"github.com/tobias-nawa/tona/app/internal/notes"
)

type fakeJobEngine struct {
	mu     sync.Mutex
	steps  []string
	idx    int
	hits   int
	reqs   []map[string]any
	onStep func(step int)
	srv    *httptest.Server
}

func newFakeJobEngine(t *testing.T, steps ...string) *fakeJobEngine {
	t.Helper()
	fe := &fakeJobEngine{steps: steps}
	fe.srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			_, _ = w.Write([]byte(`{"status":"ok"}`))
			return
		}
		var reqBody map[string]any
		_ = json.NewDecoder(r.Body).Decode(&reqBody)
		fe.mu.Lock()
		stepIdx := fe.idx
		onStep := fe.onStep
		fe.hits++
		if reqBody != nil {
			fe.reqs = append(fe.reqs, reqBody)
		}
		step := "data: [DONE]\n\n"
		if fe.idx < len(fe.steps) {
			step = fe.steps[fe.idx]
			fe.idx++
		}
		fe.mu.Unlock()
		if onStep != nil {
			onStep(stepIdx)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte(step))
	}))
	t.Cleanup(fe.srv.Close)
	return fe
}

func (fe *fakeJobEngine) requests() []map[string]any {
	fe.mu.Lock()
	defer fe.mu.Unlock()
	return append([]map[string]any(nil), fe.reqs...)
}

func jobToolSSE(id, name, args string) string {
	b, _ := json.Marshal(map[string]any{
		"choices": []map[string]any{{
			"delta": map[string]any{
				"role": "assistant",
				"tool_calls": []map[string]any{{
					"index":    0,
					"id":       id,
					"type":     "function",
					"function": map[string]string{"name": name, "arguments": args},
				}},
			},
		}},
	})
	return fmt.Sprintf("data: %s\n\ndata: [DONE]\n\n", b)
}

func jobTextSSE(text string) string {
	b, _ := json.Marshal(map[string]any{
		"choices": []map[string]any{{
			"delta": map[string]any{"role": "assistant", "content": text},
		}},
	})
	return fmt.Sprintf("data: %s\n\ndata: [DONE]\n\n", b)
}

func TestSchemaV1ToV2MigrationPreservesJobs(t *testing.T) {
	path := filepath.Join(t.TempDir(), "v1.db")
	db, err := sql.Open("sqlite", migrate.SQLiteDSN(path, ""))
	if err != nil {
		t.Fatal(err)
	}
	v1SQL := `
	CREATE TABLE jobs (
	  id TEXT PRIMARY KEY, title TEXT NOT NULL, details TEXT NOT NULL DEFAULT '',
	  kind TEXT NOT NULL, creator TEXT NOT NULL, rrule TEXT NOT NULL DEFAULT '',
	  tz TEXT NOT NULL DEFAULT 'Local', dtstart TEXT NOT NULL DEFAULT '', due_at TEXT NOT NULL DEFAULT '',
	  missed_policy TEXT NOT NULL DEFAULT 'catch_up', paused INTEGER NOT NULL DEFAULT 0,
	  done INTEGER NOT NULL DEFAULT 0, snoozed_until TEXT NOT NULL DEFAULT '',
	  last_run_at TEXT NOT NULL DEFAULT '', last_run_summary TEXT NOT NULL DEFAULT '',
	  last_run_duration_ms INTEGER NOT NULL DEFAULT 0, last_run_result_ref TEXT NOT NULL DEFAULT '',
	  last_run_status TEXT NOT NULL DEFAULT '', source_ref TEXT NOT NULL DEFAULT '',
	  created_at TEXT NOT NULL, updated_at TEXT NOT NULL
	);
	CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL) WITHOUT ROWID;
	INSERT INTO jobs (id, title, kind, creator, due_at, created_at, updated_at)
	VALUES ('0123456789abcdef0123456789abcdef', 'Existing reminder', 'reminder', 'you',
	  '2026-12-20T09:00:00Z', '2026-12-01T09:00:00Z', '2026-12-01T09:00:00Z');
	PRAGMA user_version = 1;`
	if _, err := db.Exec(v1SQL); err != nil {
		t.Fatal(err)
	}
	_ = db.Close()

	store, err := Open(path)
	if err != nil {
		t.Fatalf("Open v1 DB failed: %v", err)
	}
	defer store.Close()
	jobs, err := store.List()
	if err != nil || len(jobs) != 1 || jobs[0].Title != "Existing reminder" {
		t.Fatalf("migrated jobs: %+v err=%v", jobs, err)
	}
}

func TestDailyCapEnforces20AgentRunsPerDay(t *testing.T) {
	store, err := Open(filepath.Join(t.TempDir(), "sched.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()

	base := time.Now().UTC().Truncate(24 * time.Hour).Add(8 * time.Hour)
	job, err := store.Create(CreateInput{
		Title: "Hourly check", Kind: KindAgent, Creator: CreatorAgent,
		RRule: "FREQ=DAILY", DueAt: base, Model: "Coder small",
	})
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < MaxAgentRunsPerDay; i++ {
		if _, _, err := store.RecordRunHistory(job.ID, RunResult{
			StartedAt: base.Add(time.Duration(i) * time.Minute),
			At:        base.Add(time.Duration(i)*time.Minute + time.Second),
			Status:    "ok",
			Summary:   "Run ok",
		}); err != nil {
			t.Fatalf("run %d failed unexpectedly: %v", i+1, err)
		}
	}
	fe := newFakeJobEngine(t, jobTextSSE("should never run"))
	eng, _ := engine.New(fe.srv.URL, "")
	exec := &Executor{Store: store, Engine: eng}
	if _, _, err := exec.RunJob(context.Background(), job); !errors.Is(err, ErrDailyCap) {
		t.Fatalf("21st run error = %v, want ErrDailyCap", err)
	}
	if fe.hits != 0 {
		t.Fatalf("capped run called model %d times, want 0", fe.hits)
	}
}

func TestScheduledJobBlocksLoopsAndRespectsPermissions(t *testing.T) {
	base := t.TempDir()
	store, err := Open(filepath.Join(base, "sched.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	pages, err := notes.Open(filepath.Join(base, "notes"))
	if err != nil {
		t.Fatal(err)
	}
	defer pages.Close()
	if _, err := pages.Create("", "Home", "# Home\n\nOriginal.\n"); err != nil {
		t.Fatal(err)
	}

	fe := newFakeJobEngine(t,
		jobToolSSE("c1", "schedule", `{"action":"add","title":"Loop job","when":"every day 9:00","kind":"agent"}`),
		jobToolSSE("c2", "write_page", `{"path":"Home","text":"Overwritten without permission"}`),
		jobToolSSE("c3", "web_search", `{"queries":["leak"]}`),
	)
	eng, _ := engine.New(fe.srv.URL, "")
	job, err := store.Create(CreateInput{
		Title: "Documents only job", Kind: KindAgent, Creator: CreatorAgent,
		DueAt: time.Now().Add(time.Hour), RRule: "FREQ=DAILY",
		Permissions: Permissions{ReadDocuments: true}, // WriteNotes is false!
	})
	if err != nil {
		t.Fatal(err)
	}
	exec := &Executor{Store: store, Engine: eng, Notes: pages}
	_, rec, err := exec.RunJob(context.Background(), job)
	if err != nil {
		t.Fatal(err)
	}
	if rec.Status != "needs_approval" {
		t.Fatalf("web search in job status = %q, want needs_approval", rec.Status)
	}
	if list, _ := store.List(); len(list) != 1 {
		t.Fatalf("scheduled job spawned new jobs: %+v", list)
	}
	if text, _ := pages.Text("Home"); !strings.Contains(text, "Original.") {
		t.Fatalf("job modified notes without WriteNotes permission: %q", text)
	}
}

func openTestScheduleAndNotes(t *testing.T, homeText string) (*Store, *notes.Store) {
	t.Helper()
	base := t.TempDir()
	store, err := Open(filepath.Join(base, "sched.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { store.Close() })
	pages, err := notes.Open(filepath.Join(base, "notes"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { pages.Close() })
	if _, err := pages.Create("", "Home", homeText); err != nil {
		t.Fatal(err)
	}
	return store, pages
}

func TestScheduledJobRunHistoryAndOneClickUndo(t *testing.T) {
	store, pages := openTestScheduleAndNotes(t, "# Home\n\nBefore job.\n")
	fe := newFakeJobEngine(t,
		jobToolSSE("c1", "append_to_page", `{"path":"Home","text":"Added by weekly job."}`),
		jobToolSSE("c2", "write_page", `{"path":"WeeklyReport","text":"# Weekly\n\nGenerated."}`),
		jobTextSSE("Updated Home and created WeeklyReport."),
	)
	eng, _ := engine.New(fe.srv.URL, "")
	job, err := store.Create(CreateInput{
		Title: "Weekly summary", Kind: KindAgent, Creator: CreatorAgent,
		Model: "Coder small", DueAt: time.Now().Add(time.Hour), RRule: "FREQ=WEEKLY;BYDAY=FR",
		Permissions: Permissions{ReadNotes: true, WriteNotes: true},
	})
	if err != nil {
		t.Fatal(err)
	}
	exec := &Executor{Store: store, Engine: eng, Notes: pages}
	_, rec, err := exec.RunJob(context.Background(), job)
	if err != nil || !rec.CanUndo || rec.Status != "ok" {
		t.Fatalf("RunJob: rec=%+v err=%v", rec, err)
	}
	if text, _ := pages.Text("Home"); !strings.Contains(text, "Added by weekly job.") {
		t.Fatalf("expected updated Home note, got %q", text)
	}
	undone, err := store.UndoRun(job.ID, rec.RunID, func(snap UndoSnapshot) error {
		return UndoNoteChanges(pages, snap)
	})
	if err != nil || undone.CanUndo || undone.Status != "undone" {
		t.Fatalf("UndoRun: %+v err=%v", undone, err)
	}
	if text, _ := pages.Text("Home"); text != "# Home\n\nBefore job.\n" {
		t.Fatalf("Home after undo = %q, want exact prior text", text)
	}
	if _, err := pages.Text("WeeklyReport"); !errors.Is(err, notes.ErrNotFound) && !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("WeeklyReport should be deleted after undo, err=%v", err)
	}
	if _, err := store.UndoRun(job.ID, rec.RunID, nil); !errors.Is(err, ErrAlreadyUndone) {
		t.Fatalf("second undo error = %v, want ErrAlreadyUndone", err)
	}
}

func TestActiveAgentJobCapBlocksMassCreation(t *testing.T) {
	store, err := Open(filepath.Join(t.TempDir(), "sched.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	for i := 0; i < MaxActiveAgentJobs; i++ {
		if _, err := store.Create(CreateInput{
			Title: fmt.Sprintf("Job %d", i+1), Kind: KindAgent, Creator: CreatorAgent,
			DueAt: time.Now().Add(time.Hour), RRule: "FREQ=DAILY",
		}); err != nil {
			t.Fatalf("create %d: %v", i+1, err)
		}
	}
	if _, err := store.Create(CreateInput{
		Title: "Overflow job", Kind: KindAgent, Creator: CreatorAgent,
		DueAt: time.Now().Add(time.Hour), RRule: "FREQ=DAILY",
	}); !errors.Is(err, ErrJobCap) {
		t.Fatalf("11th agent job error = %v, want ErrJobCap", err)
	}
}

func TestExecutorEnforcesTimeoutAndStreamCap(t *testing.T) {
	store, err := Open(filepath.Join(t.TempDir(), "sched.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()

	// 1. Slow engine response must be cut off by Executor.JobTimeout.
	slowSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case <-r.Context().Done():
		case <-time.After(5 * time.Second):
		}
	}))
	defer slowSrv.Close()
	slowEng, _ := engine.New(slowSrv.URL, "")
	job, err := store.Create(CreateInput{
		Title: "Timeout check", Kind: KindAgent, Creator: CreatorAgent,
		DueAt: time.Now().Add(time.Hour), RRule: "FREQ=DAILY",
	})
	if err != nil {
		t.Fatal(err)
	}
	exec := &Executor{Store: store, Engine: slowEng, JobTimeout: 120 * time.Millisecond}
	start := time.Now()
	_, rec, err := exec.RunJob(context.Background(), job)
	if err != nil {
		t.Fatal(err)
	}
	if time.Since(start) > 2*time.Second || rec.Status != "error" {
		t.Fatalf("expected fast timeout error status, took=%v rec=%+v", time.Since(start), rec)
	}

	// 2. Oversized stream (> 64 KiB) must be bounded cleanly without unbounded allocation.
	bigChunk := strings.Repeat("A", 4096)
	var sse strings.Builder
	for i := 0; i < 40; i++ { // 160 KiB > 64 KiB cap
		b, _ := json.Marshal(map[string]any{
			"choices": []map[string]any{{"delta": map[string]any{"role": "assistant", "content": bigChunk}}},
		})
		fmt.Fprintf(&sse, "data: %s\n\n", b)
	}
	sse.WriteString("data: [DONE]\n\n")
	fe := newFakeJobEngine(t, sse.String())
	fastEng, _ := engine.New(fe.srv.URL, "")
	exec2 := &Executor{Store: store, Engine: fastEng, JobTimeout: 5 * time.Second}
	_, rec2, err := exec2.RunJob(context.Background(), job)
	if err != nil || rec2.Status != "ok" || len(rec2.Summary) == 0 {
		t.Fatalf("expected bounded stream completion, rec=%+v err=%v", rec2, err)
	}
}

func TestScheduledJobClipsToolOutputOnUTF8Boundary(t *testing.T) {
	cases := []struct {
		name     string
		prefix   int
		boundary string
	}{
		{name: "three-byte-euro", prefix: jobMaxResult - 1, boundary: "€"},
		{name: "four-byte-emoji", prefix: jobMaxResult - 2, boundary: "😀"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			noteText := strings.Repeat("a", tc.prefix) + tc.boundary + strings.Repeat("b", 128)
			store, pages := openTestScheduleAndNotes(t, noteText)
			fe := newFakeJobEngine(t,
				jobToolSSE("c1", "read_page", `{"path":"Home"}`),
				jobTextSSE("Read complete."),
			)
			eng, _ := engine.New(fe.srv.URL, "")
			job, err := store.Create(CreateInput{
				Title: "Read long note", Kind: KindAgent, Creator: CreatorAgent,
				Model: "Coder small", DueAt: time.Now().Add(time.Hour), RRule: "FREQ=DAILY",
				Permissions: Permissions{ReadNotes: true},
			})
			if err != nil {
				t.Fatal(err)
			}
			exec := &Executor{Store: store, Engine: eng, Notes: pages}
			if _, rec, err := exec.RunJob(context.Background(), job); err != nil || rec.Status != "ok" {
				t.Fatalf("RunJob: rec=%+v err=%v", rec, err)
			}
			reqs := fe.requests()
			if len(reqs) < 2 {
				t.Fatalf("expected 2 engine requests, got %d", len(reqs))
			}
			toolMsg := findToolMessageContent(t, reqs[1])
			if !utf8.ValidString(toolMsg) || strings.ContainsRune(toolMsg, '\uFFFD') {
				t.Fatalf("tool output has invalid UTF-8 or replacement rune: valid=%v", utf8.ValidString(toolMsg))
			}
			if !strings.HasSuffix(toolMsg, "\n[cut]") {
				t.Fatalf("tool output missing cut suffix")
			}
			body := strings.TrimSuffix(toolMsg, "\n[cut]")
			if len(body) != tc.prefix {
				t.Fatalf("clipped body len = %d, want %d", len(body), tc.prefix)
			}
		})
	}
}

func findToolMessageContent(t *testing.T, req map[string]any) string {
	t.Helper()
	msgs, _ := req["messages"].([]any)
	for _, raw := range msgs {
		m, _ := raw.(map[string]any)
		if m["role"] == "tool" {
			content, _ := m["content"].(string)
			return content
		}
	}
	t.Fatalf("no tool message found in engine request: %+v", req)
	return ""
}

func runTestWriteJob(t *testing.T, store *Store, pages *notes.Store, fe *fakeJobEngine) RunRecord {
	t.Helper()
	eng, _ := engine.New(fe.srv.URL, "")
	job := createJob(t, store, CreateInput{
		Title: "Write job", Kind: KindAgent, Creator: CreatorAgent, Model: "Coder small",
		DueAt: time.Now().Add(time.Hour), RRule: "FREQ=DAILY", Permissions: Permissions{ReadNotes: true, WriteNotes: true},
	})
	_, rec, err := (&Executor{Store: store, Engine: eng, Notes: pages}).RunJob(context.Background(), job)
	if err != nil {
		t.Fatalf("RunJob: %v", err)
	}
	return rec
}

func TestRunWritePageFailedWritesNotUndoable(t *testing.T) {
	for _, tc := range []struct {
		name, path, initial, after string
	}{
		{"failed_create", "draft", "", "user draft"},
		{"failed_save", "inbox", "v1", "v2"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			store, pages := openTestScheduleAndNotes(t, "# Home\n")
			if tc.initial != "" {
				if _, err := pages.Create("", tc.path, tc.initial); err != nil {
					t.Fatal(err)
				}
			}
			args := fmt.Sprintf(`{"path":%q,"text":"bad\u0000text"}`, tc.path)
			rec := runTestWriteJob(t, store, pages, newFakeJobEngine(t, jobToolSSE("c1", "write_page", args), jobTextSSE("Failed.")))
			if rec.CanUndo || rec.UndoSnapshotJSON != "" {
				t.Fatalf("failed write recorded undo snapshot: canUndo=%v snap=%q", rec.CanUndo, rec.UndoSnapshotJSON)
			}
			if tc.initial == "" {
				if _, err := pages.Create("", tc.path, tc.after); err != nil {
					t.Fatal(err)
				}
			} else if cur, err := pages.Page(tc.path); err != nil {
				t.Fatal(err)
			} else if _, err := pages.Save(tc.path, tc.after, cur.Rev); err != nil {
				t.Fatal(err)
			}
			if _, err := store.UndoRun(rec.JobID, rec.RunID, func(s UndoSnapshot) error { return UndoNoteChanges(pages, s) }); !errors.Is(err, ErrNotUndoable) {
				t.Fatalf("UndoRun err = %v, want ErrNotUndoable", err)
			}
			if text, err := pages.Text(tc.path); err != nil || text != tc.after {
				t.Fatalf("%s = %q err=%v, want %q", tc.path, text, err, tc.after)
			}
		})
	}
}

func TestRunWritePageRetryRecordsFreshPreMutationText(t *testing.T) {
	store, pages := openTestScheduleAndNotes(t, "# Home\n")
	if _, err := pages.Create("", "inbox", "v1"); err != nil {
		t.Fatal(err)
	}
	fe := newFakeJobEngine(t,
		jobToolSSE("c1", "write_page", `{"path":"inbox","text":"bad\u0000text"}`),
		jobToolSSE("c2", "write_page", `{"path":"inbox","text":"v3"}`),
		jobTextSSE("Updated inbox on retry."),
	)
	fe.onStep = func(step int) {
		if step == 1 {
			if cur, err := pages.Page("inbox"); err == nil {
				_, _ = pages.Save("inbox", "v2", cur.Rev)
			}
		}
	}
	rec := runTestWriteJob(t, store, pages, fe)
	snap, err := rec.Snapshot()
	if err != nil || !rec.CanUndo || len(snap.Notes) != 1 || !snap.Notes[0].ExistedBefore || snap.Notes[0].PreviousText != "v2" {
		t.Fatalf("unexpected retry snapshot: rec=%+v snap=%+v err=%v", rec, snap, err)
	}
	if _, err := store.UndoRun(rec.JobID, rec.RunID, func(s UndoSnapshot) error { return UndoNoteChanges(pages, s) }); err != nil {
		t.Fatalf("UndoRun: %v", err)
	}
	if text, err := pages.Text("inbox"); err != nil || text != "v2" {
		t.Fatalf("inbox after undo = %q err=%v, want v2", text, err)
	}
}
