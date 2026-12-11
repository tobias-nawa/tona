// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package agentd

import (
	"context"
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/notify"
	"github.com/tobias-nawa/tona/app/internal/schedule"
)

func TestPauseAndResumeStoresRPCAndAuth(t *testing.T) {
	dataDir := t.TempDir()
	sched, err := schedule.Open(filepath.Join(dataDir, "scheduled.db"))
	if err != nil {
		t.Fatal(err)
	}
	pol, err := notify.OpenPolicy(filepath.Join(dataDir, "notify-policy.json"))
	if err != nil {
		t.Fatal(err)
	}
	const tok = "secret-agent-token-123"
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

	// Unauthenticated pause must fail with 401.
	badClient := NewClientDirect(srv.URL, "wrong-token")
	if err := badClient.PauseStores(context.Background()); err == nil {
		t.Fatal("expected unauthenticated PauseStores to fail")
	}

	client := NewClientDirect(srv.URL, tok)
	if err := client.PauseStores(context.Background()); err != nil {
		t.Fatalf("PauseStores: %v", err)
	}

	// While paused, /agent/v1/jobs must answer 503 stores_paused and Health must stay safe.
	req, _ := http.NewRequest(http.MethodGet, srv.URL+"/agent/v1/jobs", nil)
	req.Header.Set("Authorization", "Bearer "+tok)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("GET /agent/v1/jobs while paused = %d; want 503", resp.StatusCode)
	}
	if _, err := client.Health(context.Background()); err != nil {
		t.Fatalf("Health while paused: %v", err)
	}

	// Resume must reopen scheduled.db and restore /agent/v1/jobs.
	if err := client.ResumeStores(context.Background()); err != nil {
		t.Fatalf("ResumeStores: %v", err)
	}
	req2, _ := http.NewRequest(http.MethodGet, srv.URL+"/agent/v1/jobs", nil)
	req2.Header.Set("Authorization", "Bearer "+tok)
	resp2, err := http.DefaultClient.Do(req2)
	if err != nil {
		t.Fatal(err)
	}
	_ = resp2.Body.Close()
	if resp2.StatusCode != http.StatusOK {
		t.Fatalf("GET /agent/v1/jobs after resume = %d; want 200", resp2.StatusCode)
	}
}

func TestPruneDedupMapsRemovesDeletedJobs(t *testing.T) {
	sched, err := schedule.Open(filepath.Join(t.TempDir(), "scheduled.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer sched.Close()
	d, err := New(Config{Store: sched})
	if err != nil {
		t.Fatal(err)
	}
	now := time.Now().UTC()
	d.notifiedDue["keep"] = now
	d.notifiedDue["stale"] = now
	d.dispatched["keep"] = now
	d.dispatched["stale"] = now

	d.pruneDedupMaps([]schedule.Job{{ID: "keep"}})
	if _, ok := d.notifiedDue["stale"]; ok {
		t.Fatal("stale entry remained in notifiedDue")
	}
	if _, ok := d.dispatched["stale"]; ok {
		t.Fatal("stale entry remained in dispatched")
	}
	if _, ok := d.notifiedDue["keep"]; !ok {
		t.Fatal("active entry removed from notifiedDue")
	}
}

func TestPauseStoresTimeoutRevertsPausedState(t *testing.T) {
	dataDir := t.TempDir()
	sched, err := schedule.Open(filepath.Join(dataDir, "scheduled.db"))
	if err != nil {
		t.Fatal(err)
	}
	started := make(chan struct{})
	release := make(chan struct{})
	const tok = "tok-timeout-797"
	srv := httptest.NewUnstartedServer(nil)
	port := strings.Split(srv.Listener.Addr().String(), ":")[1]
	d, err := New(Config{
		Port:         port,
		Token:        tok,
		DataDir:      dataDir,
		Store:        sched,
		EnsureEngine: func(context.Context) error { return nil },
		JobRunner: func(_ context.Context, j schedule.Job) (schedule.Job, schedule.RunRecord, error) {
			close(started)
			<-release
			return j, schedule.RunRecord{Status: "ok"}, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		close(release)
		d.WaitJobs()
		_ = d.Close()
	}()
	srv.Config.Handler = d.Handler()
	srv.Start()
	defer srv.Close()

	if !d.enqueueAgentJob(context.Background(), schedule.Job{ID: "slow-job", Title: "Slow"}) {
		t.Fatal("failed to enqueue test job")
	}
	<-started

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Millisecond)
	defer cancel()
	client := NewClientDirect(srv.URL, tok)
	err = client.PauseStores(ctx)
	if err == nil {
		t.Fatal("expected PauseStores to fail on timeout while job is running")
	}
	if errors.Is(err, ErrDaemonUnavailable) {
		t.Fatalf("PauseStores timeout mapped to ErrDaemonUnavailable: %v", err)
	}
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("PauseStores timeout err = %v; want context.DeadlineExceeded", err)
	}

	// Wait briefly for server handler to observe request cancellation and revert storesPaused.
	deadline := time.Now().Add(time.Second)
	for time.Now().Before(deadline) {
		if _, ok := d.storeForRead(); ok {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatal("daemon stayed stuck with storesPaused=true after PauseStores timeout")
}

func TestClientUnavailableMapping(t *testing.T) {
	// Missing token file -> ErrDaemonUnavailable.
	missingCli := NewClient(DefaultPort, filepath.Join(t.TempDir(), "no-such-token"))
	if _, err := missingCli.Health(context.Background()); !errors.Is(err, ErrDaemonUnavailable) {
		t.Fatalf("missing token file err = %v; want ErrDaemonUnavailable", err)
	}

	// Closed local TCP port -> connection refused -> ErrDaemonUnavailable.
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	deadAddr := ln.Addr().String()
	_ = ln.Close()
	deadCli := NewClientDirect("http://"+deadAddr, "tok")
	if err := deadCli.PauseStores(context.Background()); !errors.Is(err, ErrDaemonUnavailable) {
		t.Fatalf("connection refused err = %v; want ErrDaemonUnavailable", err)
	}

	// HTTP 500 must NOT map to ErrDaemonUnavailable.
	errSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
	}))
	defer errSrv.Close()
	cli := NewClientDirect(errSrv.URL, "tok")
	err = cli.PauseStores(context.Background())
	if err == nil || errors.Is(err, ErrDaemonUnavailable) {
		t.Fatalf("HTTP 500 err = %v; want non-nil non-ErrDaemonUnavailable", err)
	}
}
