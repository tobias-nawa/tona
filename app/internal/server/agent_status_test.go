// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/agentd"
	"github.com/tobias-nawa/tona/app/internal/notify"
	"github.com/tobias-nawa/tona/app/internal/schedule"
)

func TestAgentStatusFallbackAndLiveDaemon(t *testing.T) {
	dir := t.TempDir()
	pol, err := notify.OpenPolicy(filepath.Join(dir, "notify-policy.json"))
	if err != nil {
		t.Fatalf("OpenPolicy: %v", err)
	}
	// 1. Without a running daemon, tona-app falls back to local notify-policy.json cleanly
	f := newFixture(t, "http://127.0.0.1:8662", "")
	f.cfg.NotifyPolicy = pol
	f.h = New(f.cfg)
	f.login(t)

	res := f.do(t, f.api(http.MethodGet, "/api/agent/status", ""))
	if res.Code != http.StatusOK {
		t.Fatalf("GET /api/agent/status: %d %s", res.Code, res.Body.String())
	}
	var st agentStatusDTO
	_ = json.Unmarshal(res.Body.Bytes(), &st)
	if st.Running || st.NotifyPlatform != "browser-fallback" {
		t.Fatalf("expected browser-fallback when daemon offline, got %+v", st)
	}

	// Pause 1h + enable quiet hours via tona-app API
	res = f.do(t, f.api(http.MethodPost, "/api/agent/notifications",
		`{"minutes":60,"quiet_hours":{"enabled":true,"start":"22:00","end":"07:00"}}`))
	if res.Code != http.StatusOK {
		t.Fatalf("POST /api/agent/notifications: %d %s", res.Code, res.Body.String())
	}
	_ = json.Unmarshal(res.Body.Bytes(), &st)
	if !st.Suppressed || st.SuppressedReason != "paused" || !st.QuietHours.Enabled {
		t.Fatalf("expected paused + quiet hours, got %+v", st)
	}

	// 2. With a live local tona-agent daemon, /api/agent/status proxies live health & forwards updates
	store, err := schedule.Open(filepath.Join(dir, "scheduled.db"))
	if err != nil {
		t.Fatalf("schedule.Open: %v", err)
	}
	defer store.Close()
	tok := strings.Repeat("b", 64)
	daemon, err := agentd.New(agentd.Config{
		Port:   "8668",
		Token:  tok,
		Store:  store,
		Policy: pol,
	})
	if err != nil {
		t.Fatalf("agentd.New: %v", err)
	}
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		r.Host = "127.0.0.1:8668"
		daemon.Handler().ServeHTTP(w, r)
	}))
	defer ts.Close()

	f.cfg.AgentDaemon = agentd.NewClientDirect(ts.URL, tok)
	f.h = New(f.cfg)
	f.login(t)

	res2 := f.do(t, f.api(http.MethodPost, "/api/agent/notifications", `{"resume":true}`))
	if res2.Code != http.StatusOK {
		t.Fatalf("resume via daemon failed: %d %s", res2.Code, res2.Body.String())
	}
	var st2 agentStatusDTO
	_ = json.Unmarshal(res2.Body.Bytes(), &st2)
	if !st2.Running || st2.RSSBytes == 0 || st2.PausedUntil != "" {
		t.Fatalf("expected live daemon resumed status, got %+v", st2)
	}
}
