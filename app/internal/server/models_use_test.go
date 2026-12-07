// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/modelctl"
)

func fakeSwitchModels(t *testing.T) (*modelctl.Controller, string) {
	t.Helper()
	if runtime.GOOS == "windows" {
		t.Skip("shell script")
	}
	dir := t.TempDir()
	rec := filepath.Join(dir, "args")
	act := filepath.Join(dir, "active")
	if err := os.WriteFile(act, []byte("ornith"), 0o600); err != nil {
		t.Fatal(err)
	}
	script := `#!/bin/sh
echo "$@" >> ` + rec + `
case "$1" in
models)
  cur=$(cat ` + act + `)
  if [ "$cur" = "coder" ]; then os=installed; cs=loaded; else os=loaded; cs=installed; fi
  printf '[{"id":"ornith","name":"Ornith","state":"%s","size_gb":21.7},{"id":"coder","name":"Coder","state":"%s","size_gb":41.2},{"id":"bolt","name":"Bolt","state":"to_download","size_gb":23.0}]\n' "$os" "$cs"
  ;;
use)
  echo "$2" > ` + act + `
  echo "switched"
  ;;
esac
`
	bin := filepath.Join(dir, "tona")
	if err := os.WriteFile(bin, []byte(script), 0o700); err != nil {
		t.Fatal(err)
	}
	return modelctl.New(bin), rec
}

func TestModelUseSwitchAndValidation(t *testing.T) {
	m, rec := fakeSwitchModels(t)
	defer m.Close()
	f := newFixtureModels(t, m)

	// Switching to an already loaded model returns ok immediately without invoking `tona use`.
	job := noteCall(t, f, "POST", "/api/models/use", `{"id":"ornith"}`, http.StatusAccepted)
	if job["state"] != "ok" || job["action"] != "use" {
		t.Fatalf("already loaded model: %v", job)
	}

	// Switching to an installed model invokes `tona use coder --yes` and completes with ok.
	noteCall(t, f, "POST", "/api/models/use", `{"id":"coder"}`, http.StatusAccepted)
	done := waitModelJob(t, f, "ok")
	if done["id"] != "coder" || done["action"] != "use" {
		t.Fatalf("switch job: %v", done)
	}
	args, _ := os.ReadFile(rec)
	if !strings.Contains(string(args), "use coder --yes\n") {
		t.Errorf("expected `use coder --yes`, got: %q", args)
	}

	// Uninstalled model, option injection, and unknown JSON fields are rejected.
	if e := noteCall(t, f, "POST", "/api/models/use", `{"id":"bolt"}`, http.StatusNotFound); e["error"] != "not_installed" {
		t.Errorf("to_download model: %v", e)
	}
	if e := noteCall(t, f, "POST", "/api/models/use", `{"id":"--version"}`, http.StatusBadRequest); e["error"] != "bad_id" {
		t.Errorf("option id: %v", e)
	}
	noteCall(t, f, "POST", "/api/models/use", `{"id":"coder","extra":1}`, http.StatusBadRequest)
}

func TestModelUseGuards(t *testing.T) {
	f := newFixture(t, "http://127.0.0.1:1", "")
	if e := noteCall(t, f, "POST", "/api/models/use", `{"id":"coder"}`, http.StatusNotFound); e["error"] != "control_off" {
		t.Errorf("without control: %v", e)
	}
	m, _ := fakeSwitchModels(t)
	defer m.Close()
	f = newFixtureModels(t, m)
	req := f.api("POST", "/api/models/use", `{"id":"coder"}`)
	req.Header.Del("X-Tona-App")
	if res := f.do(t, req); res.Code != http.StatusForbidden {
		t.Errorf("missing X-Tona-App: %d", res.Code)
	}
}

func TestLiveSwitchCodingActiveGuardAndStatus(t *testing.T) {
	coding := true
	var lastIfIdle, lastForce bool
	var lastModel string
	eng := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/status":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"status":         "ok",
				"n_ctx":          131072,
				"model":          "coder",
				"coding_active":  coding,
				"coding_model":   "coder",
				"coding_project": "inference-engine",
			})
		case "/admin/switch":
			var req struct {
				Model  string `json:"model"`
				IfIdle bool   `json:"if_idle"`
				Force  bool   `json:"force"`
			}
			_ = json.NewDecoder(r.Body).Decode(&req)
			lastModel, lastIfIdle, lastForce = req.Model, req.IfIdle, req.Force
			if coding && req.IfIdle && !req.Force {
				w.WriteHeader(http.StatusConflict)
				_, _ = io.WriteString(w, `{"error":"coding_active","message":"A coding agent is active.","coding_active":true,"coding_model":"coder","coding_project":"inference-engine"}`)
				return
			}
			_, _ = io.WriteString(w, `{"status":"ok","model":"`+req.Model+`"}`)
		default:
			http.NotFound(w, r)
		}
	}))
	defer eng.Close()

	f := newFixture(t, eng.URL, "")

	// GET /api/status surfaces coding_active + project hint
	st := noteCall(t, f, "GET", "/api/status", "", http.StatusOK)
	if st["coding_active"] != true || st["coding_model"] != "coder" || st["coding_project"] != "inference-engine" {
		t.Fatalf("unexpected /api/status payload: %v", st)
	}

	// Idle-only switch (force: false) returns 409 coding_active
	conflict := noteCall(t, f, "POST", "/api/models/use", `{"model":"ornith","force":false}`, http.StatusConflict)
	if conflict["error"] != "coding_active" || conflict["coding_active"] != true || conflict["coding_project"] != "inference-engine" {
		t.Fatalf("expected coding_active conflict, got: %v", conflict)
	}
	if lastModel != "ornith" || !lastIfIdle || lastForce {
		t.Errorf("switch request: model=%q if_idle=%v force=%v", lastModel, lastIfIdle, lastForce)
	}

	// Forced switch (force: true) succeeds immediately
	ok := noteCall(t, f, "POST", "/api/models/use", `{"model":"ornith","force":true}`, http.StatusAccepted)
	if ok["state"] != "ok" || ok["live"] != true || ok["model"] != "ornith" {
		t.Fatalf("expected live ok, got: %v", ok)
	}
	if !lastForce || lastIfIdle {
		t.Errorf("forced switch flags: if_idle=%v force=%v", lastIfIdle, lastForce)
	}
}
