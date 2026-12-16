// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package schedule

import (
	"context"
	"database/sql"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/documents"
)

func openTestStore(t *testing.T) *Store {
	t.Helper()
	s, err := Open(filepath.Join(t.TempDir(), "scheduled.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = s.Close() })
	return s
}

func createJob(t *testing.T, s *Store, in CreateInput) Job {
	t.Helper()
	j, err := s.Create(in)
	if err != nil {
		t.Fatal(err)
	}
	return j
}

func TestStoreCRUDAndPersistence(t *testing.T) {
	path := filepath.Join(t.TempDir(), "scheduled.db")
	s, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	due := time.Date(2026, 12, 22, 9, 0, 0, 0, time.UTC)
	j := createJob(t, s, CreateInput{
		Title:   "Tax objection: decide",
		Details: "deadline 2 Jan 2026",
		DueAt:   due,
	})
	if j.Kind != KindReminder || j.Creator != CreatorYou || j.MissedPolicy != MissedCatchUp {
		t.Fatalf("defaults wrong: %+v", j)
	}
	paused := true
	j, err = s.Update(j.ID, UpdateInput{Paused: &paused})
	if err != nil || !j.Paused {
		t.Fatalf("pause failed: %+v, %v", j, err)
	}
	_ = s.Close()

	// Reopen to verify SQLite persistence for tona-agent handover (#289).
	s2, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer s2.Close()
	list, err := s2.List()
	if err != nil || len(list) != 1 || list[0].Title != "Tax objection: decide" || !list[0].Paused {
		t.Fatalf("after reopen: %+v, %v", list, err)
	}
	if err := s2.Delete(j.ID); err != nil {
		t.Fatal(err)
	}
	if _, err := s2.Get(j.ID); err != ErrNotFound {
		t.Fatalf("after delete: got %v, want ErrNotFound", err)
	}
}

func TestMarkDoneRecurringAndOneOff(t *testing.T) {
	s := openTestStore(t)
	now := time.Date(2026, 12, 4, 8, 5, 0, 0, time.UTC) // Fri 4 Dec 2026
	rec, err := s.Create(CreateInput{
		Title:   "Weekly deadlines",
		Kind:    KindAgent,
		Creator: CreatorAgent,
		RRule:   "FREQ=WEEKLY;BYDAY=FR",
		TZ:      "UTC",
		DTStart: time.Date(2026, 12, 4, 8, 0, 0, 0, time.UTC),
		DueAt:   time.Date(2026, 12, 4, 8, 0, 0, 0, time.UTC),
	})
	if err != nil {
		t.Fatal(err)
	}
	adv, err := s.MarkDone(rec.ID, now)
	if err != nil {
		t.Fatal(err)
	}
	wantNext := time.Date(2026, 12, 11, 8, 0, 0, 0, time.UTC)
	if adv.Done || !adv.DueAt.Equal(wantNext) {
		t.Fatalf("recurring MarkDone = (done=%v, due=%v), want (false, %v)", adv.Done, adv.DueAt, wantNext)
	}

	once, err := s.Create(CreateInput{Title: "Call bank", DueAt: now})
	if err != nil {
		t.Fatal(err)
	}
	doneJob, err := s.MarkDone(once.ID, now)
	if err != nil || !doneJob.Done {
		t.Fatalf("one-off MarkDone = %+v, %v", doneJob, err)
	}
}

func TestDocumentDeadlineBidirectionalSync(t *testing.T) {
	s := openTestStore(t)
	var hookRef string
	var hookDone bool
	s.SetDocumentDoneHook(func(ref string, done bool) error {
		hookRef = ref
		hookDone = done
		return nil
	})

	due := time.Date(2026, 12, 15, 8, 0, 0, 0, time.UTC)
	j, err := s.UpsertDocumentDeadline(DocumentDeadline{
		SourceRef: "doc:elec-2025-12:debit",
		Title:     "Electricity direct debit 87.40 EUR",
		Details:   "From the document Electricity bill December 2025",
		DueAt:     due,
	})
	if err != nil {
		t.Fatal(err)
	}
	if j.Kind != KindDocument || j.Creator != CreatorDocument {
		t.Fatalf("document job metadata: %+v", j)
	}

	// Done in Scheduled notifies Documents hook.
	if _, err := s.MarkDone(j.ID, due); err != nil {
		t.Fatal(err)
	}
	if hookRef != "doc:elec-2025-12:debit" || !hookDone {
		t.Fatalf("hook not called properly: ref=%q done=%v", hookRef, hookDone)
	}

	// Undone in Documents reflects back in Scheduled.
	if err := s.SetDocumentDeadlineDone("doc:elec-2025-12:debit", false); err != nil {
		t.Fatal(err)
	}
	got, err := s.Get(j.ID)
	if err != nil || got.Done {
		t.Fatalf("expected undone after SetDocumentDeadlineDone(false): %+v, %v", got, err)
	}
}

func TestClockCatchUpAndPolicies(t *testing.T) {
	s := openTestStore(t)
	now := time.Date(2026, 12, 5, 10, 0, 0, 0, time.UTC)
	past := now.Add(-2 * time.Hour)

	createJob(t, s, CreateInput{Title: "Rem 1", DueAt: past})
	createJob(t, s, CreateInput{Title: "Rem 2", DueAt: past})
	catchUpJob := createJob(t, s, CreateInput{
		Title: "Catch-up agent job", Kind: KindAgent, Creator: CreatorAgent,
		RRule: "FREQ=DAILY", TZ: "UTC", DTStart: past, DueAt: past, MissedPolicy: MissedCatchUp,
	})
	skipJob := createJob(t, s, CreateInput{
		Title: "Skip agent job", Kind: KindAgent, Creator: CreatorAgent,
		RRule: "FREQ=DAILY", TZ: "UTC", DTStart: past, DueAt: past, MissedPolicy: MissedSkip,
	})

	var mu sync.Mutex
	var dispatched []string
	clk := NewClock(s, func(_ context.Context, j Job) {
		mu.Lock()
		dispatched = append(dispatched, j.ID)
		mu.Unlock()
	})
	clk.now = func() time.Time { return now }

	sum, err := clk.CatchUp(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if sum == nil || sum.Reminders != 2 || sum.Jobs != 1 || sum.Text != "While tona was closed: 2 reminders, 1 job" {
		t.Fatalf("unexpected catch-up summary: %+v", sum)
	}
	if len(dispatched) != 1 || dispatched[0] != catchUpJob.ID {
		t.Fatalf("dispatched = %v, want [%s]", dispatched, catchUpJob.ID)
	}
	skipped, err := s.Get(skipJob.ID)
	if err != nil || !skipped.DueAt.After(now) || skipped.LastRunStatus != "skipped" {
		t.Fatalf("skip job not advanced: due=%v status=%q err=%v", skipped.DueAt, skipped.LastRunStatus, err)
	}
	clk.DismissCatchUp()
	if clk.CatchUpSummary() != nil {
		t.Fatal("expected nil catch-up summary after dismiss")
	}
}

func TestOpenRecoversPartialMigrationAtVersionZero(t *testing.T) {
	path := filepath.Join(t.TempDir(), "partial.db")
	db, err := sql.Open("sqlite", path)
	if err != nil {
		t.Fatal(err)
	}
	// Simulate an interrupted migration where DDL ran before PRAGMA user_version was committed.
	if _, err := db.Exec(ddl); err != nil {
		t.Fatal(err)
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}

	s, err := Open(path)
	if err != nil {
		t.Fatalf("Open failed on partial schema at user_version=0: %v", err)
	}
	defer s.Close()

	var v int
	if err := s.db.QueryRow("PRAGMA user_version").Scan(&v); err != nil || v != schemaVersion {
		t.Fatalf("user_version = %d (err %v), want %d", v, err, schemaVersion)
	}
	j := createJob(t, s, CreateInput{Title: "Recovered", DueAt: time.Now().UTC()})
	if j.Title != "Recovered" {
		t.Fatalf("unexpected job: %+v", j)
	}
}

func TestClockIdleTickPerformsNoSQLiteWrites(t *testing.T) {
	s := openTestStore(t)
	clk := NewClock(s, func(context.Context, Job) {
		t.Error("unexpected dispatch during idle tick")
	})
	clk.now = func() time.Time { return time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC) }

	var before int
	if err := s.db.QueryRow(`SELECT total_changes()`).Scan(&before); err != nil {
		t.Fatal(err)
	}
	for range 5 {
		clk.Tick(context.Background())
	}
	var after int
	if err := s.db.QueryRow(`SELECT total_changes()`).Scan(&after); err != nil {
		t.Fatal(err)
	}
	if after != before {
		t.Fatalf("idle Tick wrote %d SQLite changes, want 0", after-before)
	}
	var metaRows int
	if err := s.db.QueryRow(`SELECT count(*) FROM meta WHERE key = 'last_tick_at'`).Scan(&metaRows); err != nil {
		t.Fatal(err)
	}
	if metaRows != 0 {
		t.Fatalf("idle Tick wrote %d last_tick_at rows, want 0", metaRows)
	}
}

func TestOpenEnforcesOwnerOnlyPerms(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("POSIX permission bits not enforced on Windows")
	}
	dir := filepath.Join(t.TempDir(), "data")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	_ = os.Chmod(dir, 0o755)
	dbPath := filepath.Join(dir, "scheduled.db")
	if err := os.WriteFile(dbPath, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	_ = os.Chmod(dbPath, 0o644)

	st, err := Open(dbPath)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer st.Close()

	dirInfo, err := os.Stat(dir)
	if err != nil || dirInfo.Mode().Perm() != 0o700 {
		t.Fatalf("dir perm want 0700, got %v err=%v", dirInfo, err)
	}
	dbInfo, err := os.Stat(dbPath)
	if err != nil || dbInfo.Mode().Perm() != 0o600 {
		t.Fatalf("scheduled.db perm want 0600, got %v err=%v", dbInfo, err)
	}
}

func TestOpenRelativePath(t *testing.T) {
	t.Chdir(t.TempDir())
	st, err := Open("./rel-data/scheduled.db")
	if err != nil {
		t.Fatalf("Open relative path: %v", err)
	}
	defer st.Close()
	if _, err := st.List(); err != nil {
		t.Fatalf("List on relative DB: %v", err)
	}
}

func TestDocumentReminderLimitsMatchSchedule(t *testing.T) {
	if documents.ReminderTitleMax != MaxTitle || documents.ReminderDetailsMax != MaxDetails {
		t.Fatalf("documents limits %d/%d differ from schedule %d/%d",
			documents.ReminderTitleMax, documents.ReminderDetailsMax, MaxTitle, MaxDetails)
	}
}
