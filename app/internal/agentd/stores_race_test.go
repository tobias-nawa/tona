// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agentd

import (
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/notify"
	"github.com/tobias-nawa/tona/app/internal/schedule"
)

type blockingNotifier struct {
	entered chan struct{}
	release chan struct{}
	done    atomic.Bool
	once    sync.Once
}

func (b *blockingNotifier) Available() bool  { return true }
func (b *blockingNotifier) Platform() string { return "test" }
func (b *blockingNotifier) Close() error     { return nil }
func (b *blockingNotifier) Send(_ context.Context, _ notify.Notification) (string, error) {
	b.once.Do(func() { close(b.entered) })
	<-b.release
	b.done.Store(true)
	return "ok", nil
}

func TestPauseStoresWaitsForActiveTick(t *testing.T) {
	dataDir := t.TempDir()
	sched, err := schedule.Open(filepath.Join(dataDir, "scheduled.db"))
	if err != nil {
		t.Fatal(err)
	}
	now := time.Now().UTC()
	if _, err := sched.Create(schedule.CreateInput{
		Title: "Due reminder",
		Kind:  schedule.KindReminder,
		DueAt: now.Add(-time.Minute),
	}); err != nil {
		t.Fatal(err)
	}

	notif := &blockingNotifier{
		entered: make(chan struct{}),
		release: make(chan struct{}),
	}
	var closedDuringTick atomic.Bool
	d, err := New(Config{
		DataDir:  dataDir,
		Store:    sched,
		Notifier: notif,
		CloseStores: func() error {
			if !notif.done.Load() {
				closedDuringTick.Store(true)
			}
			return sched.Close()
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer d.Close()

	tickFinished := make(chan struct{})
	go func() {
		d.Tick(context.Background())
		close(tickFinished)
	}()
	<-notif.entered

	pauseDone := make(chan error, 1)
	go func() {
		pauseDone <- d.PauseStores(context.Background())
	}()

	select {
	case err := <-pauseDone:
		t.Fatalf("PauseStores returned early while Tick was active: err=%v", err)
	case <-time.After(60 * time.Millisecond):
	}

	close(notif.release)
	<-tickFinished
	if err := <-pauseDone; err != nil {
		t.Fatalf("PauseStores: %v", err)
	}
	if closedDuringTick.Load() {
		t.Fatal("CloseStores ran before active Tick finished")
	}
}

func TestPauseStoresBlocksPolicyWritesEnqueueAndUpdateNotice(t *testing.T) {
	dataDir := t.TempDir()
	sched, err := schedule.Open(filepath.Join(dataDir, "scheduled.db"))
	if err != nil {
		t.Fatal(err)
	}
	polPath := filepath.Join(dataDir, "notify-policy.json")
	pol, err := notify.OpenPolicy(polPath)
	if err != nil {
		t.Fatal(err)
	}
	const tok = "tok-pause-857"
	srv := httptest.NewUnstartedServer(nil)
	port := strings.Split(srv.Listener.Addr().String(), ":")[1]
	d, err := New(Config{
		Port:    port,
		Token:   tok,
		DataDir: dataDir,
		Store:   sched,
		Policy:  pol,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer d.Close()
	srv.Config.Handler = d.Handler()
	srv.Start()
	defer srv.Close()

	if err := d.PauseStores(context.Background()); err != nil {
		t.Fatalf("PauseStores: %v", err)
	}

	req, err := http.NewRequest(
		http.MethodPost,
		srv.URL+"/agent/v1/notifications/pause",
		strings.NewReader(`{"minutes":30}`),
	)
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Authorization", "Bearer "+tok)
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("POST /agent/v1/notifications/pause while paused = %d, want 503", resp.StatusCode)
	}
	if _, err := os.Stat(polPath); !os.IsNotExist(err) {
		t.Fatalf("notify-policy.json written while paused: stat err=%v", err)
	}

	if d.enqueueAgentJob(context.Background(), schedule.Job{ID: "paused-job", Title: "Blocked"}) {
		t.Fatal("enqueueAgentJob succeeded while stores are paused")
	}
	if d.saveLastNotifiedVersion("1.2.3") {
		t.Fatal("saveLastNotifiedVersion succeeded while stores are paused")
	}
	if _, err := os.Stat(filepath.Join(dataDir, updateNotifiedFile)); !os.IsNotExist(err) {
		t.Fatalf("update-notified.json written while paused: stat err=%v", err)
	}

	if err := d.ResumeStores(); err != nil {
		t.Fatalf("ResumeStores: %v", err)
	}
	if !d.saveLastNotifiedVersion("1.2.3") {
		t.Fatal("saveLastNotifiedVersion failed after ResumeStores")
	}
	if _, err := os.Stat(filepath.Join(dataDir, updateNotifiedFile)); err != nil {
		t.Fatalf("update-notified.json missing after ResumeStores: %v", err)
	}
}
