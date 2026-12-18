// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/modelctl"
)

// fakeModels is a controller over a script that answers like tona's `models` commands and records its arguments.
func fakeModels(t *testing.T) (*modelctl.Controller, string) {
	t.Helper()
	if runtime.GOOS == "windows" {
		t.Skip("shell script")
	}
	rec := filepath.Join(t.TempDir(), "args")
	script := `#!/bin/sh
echo "$@" >> ` + rec + `
case "$1 $2" in
"models --json") echo '[{"id":"bolt","name":"Bolt","state":"to_download","size_gb":41,"tasks":["coding"],"decode_tok_s":55,"decode_tok_s_high":72,"speed_basis":"measured"}]';;
"models get") case "$*" in
  *--yes*) echo '{"event":"progress","line":"50 %"}'; echo '{"event":"done"}';;
  *) echo '{"event":"licence","size_gb":41,"licence":{"name":"MIT","url":"https://example.org"}}'; echo '{"event":"needs_confirm"}';;
  esac;;
esac
`
	p := filepath.Join(t.TempDir(), "tona")
	if err := os.WriteFile(p, []byte(script), 0o700); err != nil {
		t.Fatal(err)
	}
	return modelctl.New(p), rec
}

func newFixtureModels(t *testing.T, m *modelctl.Controller) *fixture {
	t.Helper()
	f := newFixture(t, "http://127.0.0.1:1", "")
	f.cfg.Models = m
	f.h = New(f.cfg)
	f.login(t)
	return f
}

func waitModelJob(t *testing.T, f *fixture, state string) map[string]any {
	t.Helper()
	for i := 0; i < 300; i++ {
		res := noteCall(t, f, "GET", "/api/models/install", "", http.StatusOK)
		if j, _ := res["job"].(map[string]any); j != nil && j["state"] == state {
			return j
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("no job in state %s", state)
	return nil
}

func TestModelInstallTwoSteps(t *testing.T) {
	m, rec := fakeModels(t)
	defer m.Close()
	f := newFixtureModels(t, m)
	list := noteCall(t, f, "GET", "/api/models", "", http.StatusOK)
	if ms, _ := list["models"].([]any); len(ms) != 1 {
		t.Errorf("list: %v", list)
	}
	// Nothing was shown yet: a client cannot skip the licence step
	if e := noteCall(t, f, "POST", "/api/models/install", `{"id":"bolt","confirm":true}`, http.StatusConflict); e["error"] != "licence_first" {
		t.Errorf("download without licence: %v", e)
	}
	noteCall(t, f, "POST", "/api/models/install", `{"id":"bolt"}`, http.StatusAccepted)
	j := waitModelJob(t, f, "needs_confirm")
	if lic, _ := j["licence"].(map[string]any); lic["name"] != "MIT" {
		t.Errorf("licence: %v", j)
	}
	if got, _ := os.ReadFile(rec); !strings.HasSuffix(string(got), "models get bolt --json\n") {
		t.Errorf("preview arguments: %q", got)
	}
	noteCall(t, f, "POST", "/api/models/install", `{"id":"bolt","confirm":true}`, http.StatusAccepted)
	if j := waitModelJob(t, f, "ok"); j["line"] != "50 %" {
		t.Errorf("download: %v", j)
	}
}

func TestModelRoutesErrors(t *testing.T) {
	f := newFixture(t, "http://127.0.0.1:1", "")
	offList := noteCall(t, f, "GET", "/api/models", "", http.StatusOK)
	if ctrl, ok := offList["control"].(bool); !ok || ctrl {
		t.Errorf("/api/models without control expected control=false: %v", offList)
	}
	if ms, ok := offList["models"].([]any); !ok || len(ms) != 0 {
		t.Errorf("/api/models without control expected empty models: %v", offList)
	}
	if e := noteCall(t, f, "GET", "/api/models/install", "", http.StatusNotFound); e["error"] != "control_off" {
		t.Errorf("/api/models/install without control: %v", e)
	}
	noteCall(t, f, "POST", "/api/models/install", `{"id":"bolt"}`, http.StatusNotFound)
	m, rec := fakeModels(t)
	defer m.Close()
	f = newFixtureModels(t, m)
	if e := noteCall(t, f, "POST", "/api/models/install", `{"id":"--help"}`, http.StatusBadRequest); e["error"] != "bad_id" {
		t.Errorf("option as id: %v", e)
	}
	if e := noteCall(t, f, "POST", "/api/models/install", `{"id":"nope"}`, http.StatusNotFound); e["error"] != "unknown_model" {
		t.Errorf("unknown: %v", e)
	}
	noteCall(t, f, "POST", "/api/models/install", `{"id":"bolt","cmd":"x"}`, http.StatusBadRequest) // unknown fields
	if got, _ := os.ReadFile(rec); strings.Contains(string(got), "models get") {
		t.Errorf("a refused request ran tona get: %q", got)
	}
}

func TestModelRoutesNeedEveryCheck(t *testing.T) {
	m, rec := fakeModels(t)
	defer m.Close()
	f := newFixtureModels(t, m)
	body := `{"id":"bolt","confirm":true}`
	req := f.api("POST", "/api/models/install", body)
	req.Header.Del("Cookie")
	if res := f.do(t, req); res.Code != http.StatusUnauthorized {
		t.Errorf("without a session: %d", res.Code)
	}
	for name, change := range map[string]func(*http.Request){
		"foreign origin": func(q *http.Request) { q.Header.Set("Origin", "https://attacker.example") },
		"no origin":      func(q *http.Request) { q.Header.Del("Origin") },
		"no app header":  func(q *http.Request) { q.Header.Del("X-Tona-App") },
		"cross-site":     func(q *http.Request) { q.Header.Set("Sec-Fetch-Site", "cross-site") },
		"wrong host":     func(q *http.Request) { q.Host = "attacker.example:8667" },
		"form post":      func(q *http.Request) { q.Header.Set("Content-Type", "application/x-www-form-urlencoded") },
	} {
		req := f.api("POST", "/api/models/install", body)
		change(req)
		if res := f.do(t, req); res.Code != http.StatusForbidden && res.Code != http.StatusUnsupportedMediaType {
			t.Errorf("%s: %d", name, res.Code)
		}
	}
	if res := f.do(t, f.api("GET", "/api/models/install", "")); res.Code != http.StatusOK {
		t.Errorf("job status: %d", res.Code)
	}
	if _, err := os.Stat(rec); err == nil {
		t.Error("tona ran for a refused request")
	}
}

func TestModelRecommendAndChatMissing(t *testing.T) {
	m, _ := fakeModels(t)
	defer m.Close()
	f := newFixtureModels(t, m)

	rec := noteCall(t, f, "GET", "/api/models/recommend?task=coding", "", http.StatusOK)
	if missing, _ := rec["missing"].(bool); !missing {
		t.Fatalf("expected missing=true: %v", rec)
	}
	model, _ := rec["model"].(map[string]any)
	if model["id"] != "bolt" || model["decode_tok_s"] != float64(55) {
		t.Fatalf("unexpected recommended model: %v", model)
	}
	if e := noteCall(t, f, "GET", "/api/models/recommend?task=BAD!TASK", "", http.StatusBadRequest); e["error"] != "bad_task" {
		t.Fatalf("bad task: %v", e)
	}

	// When the engine is not running and no model is installed, sending a chat message answers model_missing.
	chat, err := f.store.Create("Test")
	if err != nil {
		t.Fatal(err)
	}
	res := noteCall(t, f, "POST", "/api/chats/"+chat.ID+"/messages", `{"content":"Hello"}`, http.StatusServiceUnavailable)
	if res["error"] != "model_missing" {
		t.Fatalf("expected model_missing, got: %v", res)
	}
	if rm, _ := res["model"].(map[string]any); rm == nil || rm["id"] != "bolt" {
		t.Fatalf("expected model payload in model_missing: %v", res)
	}
}

func TestModelUseLiveAndFallback(t *testing.T) {
	status := http.StatusOK
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost || r.URL.Path != "/admin/switch" {
			http.NotFound(w, r)
			return
		}
		w.WriteHeader(status)
		if status == http.StatusOK {
			_, _ = w.Write([]byte(`{"status":"switched","model":"coder","display_name":"Coder","n_ctx":131072,"loaded":true}`))
		} else {
			_, _ = w.Write([]byte(`{"error":"cannot load"}`))
		}
	}))
	defer srv.Close()

	m, rec := fakeSwitchModels(t)
	defer m.Close()
	eng, err := engine.New(srv.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	f := newFixture(t, srv.URL, "")
	f.cfg.Engine = eng
	f.cfg.Models = m
	f.h = New(f.cfg)
	f.login(t)

	// Invalid model id rejected before hitting engine or CLI
	if e := noteCall(t, f, "POST", "/api/models/use", `{"id":"--bad"}`, http.StatusBadRequest); e["error"] != "bad_id" {
		t.Fatalf("bad id: %v", e)
	}

	// Live switch via /admin/switch succeeds immediately and persists with --no-restart
	res := noteCall(t, f, "POST", "/api/models/use", `{"id":"coder"}`, http.StatusAccepted)
	if res["live"] != true || res["state"] != "ok" || res["action"] != "use" || res["id"] != "coder" {
		t.Fatalf("live switch: %v", res)
	}
	if got, _ := os.ReadFile(rec); !strings.Contains(string(got), "use coder --no-restart\n") {
		t.Errorf("expected --no-restart persist, got: %q", got)
	}

	// 404 from /admin/switch falls back to `tona use <id> --yes` background job
	status = http.StatusNotFound
	noteCall(t, f, "POST", "/api/models/use", `{"id":"ornith"}`, http.StatusAccepted)
	done := waitModelJob(t, f, "ok")
	if done["id"] != "ornith" || done["action"] != "use" {
		t.Fatalf("fallback switch job: %v", done)
	}
	if got, _ := os.ReadFile(rec); !strings.Contains(string(got), "use ornith --yes\n") {
		t.Errorf("expected --yes fallback, got: %q", got)
	}

	// 503 load error surfaces directly without falling back to restart
	status = http.StatusServiceUnavailable
	if e := noteCall(t, f, "POST", "/api/models/use", `{"id":"coder"}`, http.StatusServiceUnavailable); e["error"] != "switch_failed" {
		t.Fatalf("503 switch error: %v", e)
	}
}

func TestModelListControlOffIncludesActiveEngineModel(t *testing.T) {
	t.Run("v1_models_display_name", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/v1/models" {
				_, _ = w.Write([]byte(`{"data":[{"id":"ornith-1.5-35b","display_name":"Ornith 1.5 35B","loaded":true,"active":true,"state":"loaded"}]}`))
				return
			}
			http.NotFound(w, r)
		}))
		defer srv.Close()

		f := newFixture(t, srv.URL, "")
		res := noteCall(t, f, "GET", "/api/models", "", http.StatusOK)
		if ctrl, ok := res["control"].(bool); !ok || ctrl {
			t.Fatalf("expected control=false, got %v", res)
		}
		ms, _ := res["models"].([]any)
		if len(ms) != 1 {
			t.Fatalf("expected 1 loaded model, got %v", res)
		}
		m, _ := ms[0].(map[string]any)
		if m["id"] != "ornith-1.5-35b" || m["name"] != "Ornith 1.5 35B" || m["state"] != "loaded" {
			t.Fatalf("unexpected model entry: %v", m)
		}
	})

	t.Run("status_fallback", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/status" {
				_, _ = w.Write([]byte(`{"model":"ornith-1.5-35b","n_ctx":131072}`))
				return
			}
			http.NotFound(w, r)
		}))
		defer srv.Close()

		f := newFixture(t, srv.URL, "")
		res := noteCall(t, f, "GET", "/api/models", "", http.StatusOK)
		if ctrl, ok := res["control"].(bool); !ok || ctrl {
			t.Fatalf("expected control=false, got %v", res)
		}
		ms, _ := res["models"].([]any)
		if len(ms) != 1 {
			t.Fatalf("expected 1 fallback model, got %v", res)
		}
		m, _ := ms[0].(map[string]any)
		if m["id"] != "ornith-1.5-35b" || m["name"] != "ornith-1.5-35b" || m["state"] != "loaded" {
			t.Fatalf("unexpected fallback model entry: %v", m)
		}
	})
}

func TestChatModelsDropsSpeechModels(t *testing.T) {
	list := []modelctl.Model{
		{ID: "ornith", Tasks: []string{"coding", "knowledge"}},
		{ID: "cohere-transcribe-2.0", Tasks: []string{"transcription"}},
		{ID: "unknown"},
	}
	got := chatModels(list)
	if len(got) != 2 || got[0].ID != "ornith" || got[1].ID != "unknown" {
		t.Errorf("chat models: %+v", got)
	}
}
