// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package schedule

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/notes"
)

func newWriteJob(t *testing.T, store *Store, title string) Job {
	t.Helper()
	job, err := store.Create(CreateInput{
		Title: title, Kind: KindAgent, Creator: CreatorAgent,
		Model: "Coder small", DueAt: time.Now().Add(time.Hour), RRule: "FREQ=WEEKLY;BYDAY=FR",
		Permissions: Permissions{ReadNotes: true, WriteNotes: true},
	})
	if err != nil {
		t.Fatal(err)
	}
	return job
}

func undoRun(store *Store, pages *notes.Store, rec RunRecord) (RunRecord, error) {
	return store.UndoRun(rec.JobID, rec.RunID, func(s UndoSnapshot) error { return UndoNoteChanges(pages, s) })
}

func TestUndoRefusesWhenUserEditedAfterRun(t *testing.T) {
	store, pages := openTestScheduleAndNotes(t, "v1")
	fe := newFakeJobEngine(t,
		jobToolSSE("c1", "write_page", `{"path":"Home","text":"v2 job"}`),
		jobTextSSE("done"),
	)
	rec := runTestWriteJob(t, store, pages, fe)
	cur, err := pages.Page("Home")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := pages.Save("Home", "v3 user edit after run", cur.Rev); err != nil {
		t.Fatal(err)
	}
	if _, err := undoRun(store, pages, rec); !errors.Is(err, notes.ErrConflict) {
		t.Fatalf("undo after user edit = %v, want notes.ErrConflict", err)
	}
	if text, _ := pages.Text("Home"); text != "v3 user edit after run" {
		t.Fatalf("user edit lost: %q", text)
	}
	runs, _ := store.ListRuns(rec.JobID, 5)
	if len(runs) != 1 || runs[0].Status == "undone" || !runs[0].CanUndo {
		t.Fatalf("refused undo must leave the run undoable: %+v", runs)
	}
}

func TestUndoOfOlderRunRefusedWhenNewerRunChangedNotes(t *testing.T) {
	store, pages := openTestScheduleAndNotes(t, "v1")
	job := newWriteJob(t, store, "Twice")
	exec := &Executor{Store: store, Notes: pages}
	var recs []RunRecord
	for _, text := range []string{"run one", "run two"} {
		fe := newFakeJobEngine(t, jobToolSSE("c1", "write_page", `{"path":"Home","text":"`+text+`"}`), jobTextSSE("ok"))
		eng, _ := engine.New(fe.srv.URL, "")
		exec.Engine = eng
		_, rec, err := exec.RunJob(context.Background(), job)
		if err != nil {
			t.Fatal(err)
		}
		recs = append(recs, rec)
	}
	if _, err := undoRun(store, pages, recs[0]); !errors.Is(err, notes.ErrConflict) {
		t.Fatalf("undo of older run = %v, want notes.ErrConflict", err)
	}
	if text, _ := pages.Text("Home"); text != "run two" {
		t.Fatalf("newer run changes lost: %q", text)
	}
}

func TestSnapshotUndoRefusesChangedOrDeletedPages(t *testing.T) {
	store, pages := openTestScheduleAndNotes(t, "v1")
	fe := newFakeJobEngine(t,
		jobToolSSE("c1", "write_page", `{"path":"Home","text":"v2 job"}`),
		jobToolSSE("c2", "write_page", `{"path":"Fresh","text":"created by job"}`),
		jobTextSSE("done"),
	)
	rec := runTestWriteJob(t, store, pages, fe)
	snap, err := rec.Snapshot()
	if err != nil || len(snap.Notes) != 2 || snap.Notes[0].Final == nil {
		t.Fatalf("snapshot must record final texts: %+v err=%v", snap, err)
	}
	snap.TaskID = "" // journal no longer knows the run: snapshot path
	cur, _ := pages.Page("Fresh")
	if _, err := pages.Save("Fresh", "user worked here", cur.Rev); err != nil {
		t.Fatal(err)
	}
	if err := UndoNoteChanges(pages, snap); !errors.Is(err, notes.ErrConflict) {
		t.Fatalf("snapshot undo over edited page = %v, want ErrConflict", err)
	}
	if text, _ := pages.Text("Fresh"); text != "user worked here" {
		t.Fatalf("created page edited by user must survive: %q", text)
	}
	if text, _ := pages.Text("Home"); text != "v2 job" {
		t.Fatalf("no page may change when one conflicts: %q", text)
	}
	if _, err := pages.Save("Fresh", "created by job", mustRev(t, pages, "Fresh")); err != nil {
		t.Fatal(err)
	}
	if err := UndoNoteChanges(pages, snap); err != nil {
		t.Fatalf("snapshot undo of unchanged pages: %v", err)
	}
	if text, _ := pages.Text("Home"); text != "v1" {
		t.Fatalf("Home after snapshot undo = %q", text)
	}
}

func mustRev(t *testing.T, pages *notes.Store, path string) string {
	t.Helper()
	cur, err := pages.Page(path)
	if err != nil {
		t.Fatal(err)
	}
	return cur.Rev
}

func TestConcurrentRunAtCapBoundaryKeepsRecordOfStartedRun(t *testing.T) {
	store, pages := openTestScheduleAndNotes(t, "v1")
	job := newWriteJob(t, store, "Racer")
	base := time.Now().UTC()
	for i := 0; i < MaxAgentRunsPerDay-1; i++ {
		if _, _, err := store.RecordRunHistory(job.ID, RunResult{StartedAt: base, At: base.Add(time.Second), Status: "ok"}); err != nil {
			t.Fatal(err)
		}
	}
	fe := newFakeJobEngine(t, jobToolSSE("c1", "write_page", `{"path":"Report","text":"written by job"}`), jobTextSSE("ok"))
	eng, _ := engine.New(fe.srv.URL, "")
	exec := &Executor{Store: store, Engine: eng, Notes: pages}
	var secondErr error
	fe.onStep = func(step int) {
		if step == 0 {
			_, _, secondErr = exec.RunJob(context.Background(), job)
		}
	}
	_, rec, err := exec.RunJob(context.Background(), job)
	if err != nil || rec.Status != "ok" || !rec.CanUndo {
		t.Fatalf("first run: rec=%+v err=%v", rec, err)
	}
	if !errors.Is(secondErr, ErrDailyCap) {
		t.Fatalf("second concurrent run = %v, want ErrDailyCap before it runs", secondErr)
	}
	if n, _ := store.CountAgentRunsOnDay(base); n != MaxAgentRunsPerDay {
		t.Fatalf("runs recorded = %d, want %d", n, MaxAgentRunsPerDay)
	}
	if ok, _, _ := store.CanRunAgentJob(base); ok {
		t.Fatal("cap must be reached")
	}
}
