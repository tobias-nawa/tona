// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package agentd

import (
	"context"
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
