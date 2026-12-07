// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"net/http"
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
