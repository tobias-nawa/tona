// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agentd

import (
	"context"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/schedule"
)

func setupPauseEnsureFixture(t *testing.T, now time.Time) (*Daemon, *schedule.Store, schedule.Job, schedule.Job, chan struct{}, chan struct{}) {
	t.Helper()
	dataDir := t.TempDir()
	sched, err := schedule.Open(filepath.Join(dataDir, "scheduled.db"))
	if err != nil {
		t.Fatal(err)
	}
	job1, err := sched.Create(schedule.CreateInput{
		Title: "In-flight job", Kind: schedule.KindAgent, Prompt: "Summarize status", DueAt: now.Add(-2 * time.Minute),
	})
	if err != nil {
		t.Fatal(err)
	}
	job2, err := sched.Create(schedule.CreateInput{
		Title: "Queued job", Kind: schedule.KindAgent, Prompt: "Second summary", DueAt: now.Add(-time.Minute),
	})
	if err != nil {
		t.Fatal(err)
	}
	engSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"All good.\"}}]}\n\ndata: [DONE]\n\n"))
	}))
	t.Cleanup(engSrv.Close)
	engClient, err := engine.New(engSrv.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	enteredEnsure := make(chan struct{})
	releaseEnsure := make(chan struct{})
	var ensureOnce sync.Once
	d, err := New(Config{
		DataDir: dataDir,
		Store:   sched,
		Engine:  engClient,
		EnsureEngine: func(context.Context) error {
			ensureOnce.Do(func() { close(enteredEnsure) })
			<-releaseEnsure
			return nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = d.Close() })
	return d, sched, job1, job2, enteredEnsure, releaseEnsure
}

func TestPauseStoresDuringEnsureEngineLetsInFlightFinishAndReleasesQueuedLease(t *testing.T) {
	now := time.Now().UTC()
	d, sched, job1, job2, enteredEnsure, releaseEnsure := setupPauseEnsureFixture(t, now)

	if !d.claimAgentDispatch(sched, job1, now) || !d.claimAgentDispatch(sched, job2, now) {
		t.Fatal("failed to claim both jobs")
	}
	if !d.enqueueAgentJob(context.Background(), job1) || !d.enqueueAgentJob(context.Background(), job2) {
		t.Fatal("failed to enqueue both jobs")
	}
	<-enteredEnsure

	pauseDone := make(chan error, 1)
	go func() {
		pauseDone <- d.PauseStores(context.Background())
	}()

	deadline := time.Now().Add(2 * time.Second)
	for !d.isStoresPaused() {
		if time.Now().After(deadline) {
			close(releaseEnsure)
			t.Fatal("PauseStores did not set storesPaused while EnsureEngine blocked")
		}
		time.Sleep(5 * time.Millisecond)
	}
	close(releaseEnsure)

	if err := <-pauseDone; err != nil {
		t.Fatalf("PauseStores failed: %v", err)
	}
	if err := d.ResumeStores(); err != nil {
		t.Fatalf("ResumeStores failed: %v", err)
	}
	assertJob1FinishedAndJob2LeaseReleased(t, d, job1.ID, job2.ID, now)
}

func assertJob1FinishedAndJob2LeaseReleased(t *testing.T, d *Daemon, job1ID, job2ID string, now time.Time) {
	t.Helper()
	reopened, ok := d.storeForRead()
	if !ok {
		t.Fatal("store not available after ResumeStores")
	}
	runs1, err := reopened.ListRuns(job1ID, 5)
	if err != nil || len(runs1) != 1 || runs1[0].Status != "ok" {
		t.Fatalf("job1 runs after pause/resume = %+v (err=%v); want 1 ok run", runs1, err)
	}
	runs2, err := reopened.ListRuns(job2ID, 5)
	if err != nil || len(runs2) != 0 {
		t.Fatalf("queued job2 should not have run while paused: runs=%+v err=%v", runs2, err)
	}
	got2, err := reopened.Get(job2ID)
	if err != nil {
		t.Fatal(err)
	}
	claimed, err := reopened.ClaimJob(got2.ID, "other-owner", got2.DueAt, now.Add(time.Second), schedule.DefaultLeaseTTL)
	if err != nil || !claimed {
		t.Fatalf("queued job2 lease remained stuck in SQLite after PauseStores: claimed=%v err=%v", claimed, err)
	}
}
