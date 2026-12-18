// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/enginectl"
)

// fakeControl is a controller over a script that records its arguments. The real engine never starts.
func fakeControl(t *testing.T, script string) (*enginectl.Controller, string) {
	t.Helper()
	if runtime.GOOS == "windows" {
		t.Skip("shell script")
	}
	dir := t.TempDir()
	rec := filepath.Join(dir, "args")
	bin := filepath.Join(dir, "tona")
	if err := os.WriteFile(bin, []byte("#!/bin/sh\necho \"$@\" >> "+rec+"\n"+script+"\n"), 0o700); err != nil {
		t.Fatal(err)
	}
	c, err := enginectl.New(bin, "")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(c.Close)
	return c, rec
}

func waitJob(t *testing.T, f *fixture) map[string]any {
	t.Helper()
	for i := 0; i < 200; i++ {
		st := noteCall(t, f, "GET", "/api/engine", "", http.StatusOK)
		if j, ok := st["job"].(map[string]any); ok && j["state"] != "running" {
			return j
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatal("job did not finish")
	return nil
}

func TestEngineStartStopThroughTheFixedProgram(t *testing.T) {
	ctl, rec := fakeControl(t, `echo "started on port 8662"`)
	f := newFixtureControl(t, "http://127.0.0.1:1", "", ctl)
	st := noteCall(t, f, "GET", "/api/engine", "", http.StatusOK)
	if st["control"] != true || st["job"] != nil {
		t.Errorf("status before: %v", st)
	}
	noteCall(t, f, "POST", "/api/engine/start", `{}`, http.StatusAccepted)
	if j := waitJob(t, f); j["state"] != "ok" || j["action"] != "start" {
		t.Errorf("start job: %v", j)
	}
	noteCall(t, f, "POST", "/api/engine/stop", `{"confirm":true}`, http.StatusAccepted)
	waitJob(t, f)
	if got, _ := os.ReadFile(rec); string(got) != "start\nstop\n" {
		t.Errorf("program arguments: %q", got)
	}
}

func TestEngineStopNeedsConfirmAndOnlyKnownFields(t *testing.T) {
	ctl, rec := fakeControl(t, "true")
	f := newFixtureControl(t, "http://127.0.0.1:1", "", ctl)
	for _, body := range []string{`{}`, `{"confirm":false}`} {
		if e := noteCall(t, f, "POST", "/api/engine/stop", body, http.StatusBadRequest); e["error"] != "confirm" {
			t.Errorf("%s: %v", body, e)
		}
	}
	// Nothing from the browser reaches the command line: unknown fields are refused.
	noteCall(t, f, "POST", "/api/engine/start", `{"args":["--evil"]}`, http.StatusBadRequest)
	noteCall(t, f, "POST", "/api/engine/stop", `{"confirm":true,"cmd":"rm"}`, http.StatusBadRequest)
	noteCall(t, f, "POST", "/api/engine/restart", `{}`, http.StatusNotFound)
	if _, err := os.Stat(rec); err == nil {
		t.Error("the program ran for a refused request")
	}
}

func TestEngineControlRoutesNeedEveryCheck(t *testing.T) {
	ctl, rec := fakeControl(t, "true")
	f := newFixtureControl(t, "http://127.0.0.1:1", "", ctl)
	for _, path := range []string{"/api/engine/start", "/api/engine/stop"} {
		body := `{"confirm":true}`
		if path == "/api/engine/start" {
			body = `{}`
		}
		req := f.api("POST", path, body)
		req.Header.Del("Cookie")
		if res := f.do(t, req); res.Code != http.StatusUnauthorized {
			t.Errorf("%s without a session: %d", path, res.Code)
		}
		for name, change := range map[string]func(*http.Request){
			"foreign origin": func(q *http.Request) { q.Header.Set("Origin", "https://attacker.example") },
			"no origin":      func(q *http.Request) { q.Header.Del("Origin") },
			"no app header":  func(q *http.Request) { q.Header.Del("X-Tona-App") },
			"cross-site":     func(q *http.Request) { q.Header.Set("Sec-Fetch-Site", "cross-site") },
			"wrong host":     func(q *http.Request) { q.Host = "attacker.example:8667" },
			"form post":      func(q *http.Request) { q.Header.Set("Content-Type", "application/x-www-form-urlencoded") },
		} {
			req := f.api("POST", path, body)
			change(req)
			res := f.do(t, req)
			if res.Code != http.StatusForbidden && res.Code != http.StatusUnsupportedMediaType {
				t.Errorf("%s, %s: %d", path, name, res.Code)
			}
		}
		if res := f.do(t, f.api("GET", path, "")); res.Code == http.StatusAccepted {
			t.Errorf("GET %s ran the program", path)
		}
	}
	if _, err := os.Stat(rec); err == nil {
		t.Error("the program ran for a refused request")
	}
}

func TestEngineControlOffAndBusyAndFailure(t *testing.T) {
	f := newFixture(t, "http://127.0.0.1:1", "")
	if st := noteCall(t, f, "GET", "/api/engine", "", http.StatusOK); st["control"] != false || st["job"] != nil {
		t.Errorf("status without control: %v", st)
	}
	if e := noteCall(t, f, "POST", "/api/engine/start", `{}`, http.StatusNotFound); e["error"] != "control_off" {
		t.Errorf("start without control: %v", e)
	}
	noteCall(t, f, "POST", "/api/engine/stop", `{"confirm":true}`, http.StatusNotFound)

	ctl, _ := fakeControl(t, `sleep 0.3; echo "no GPU found"; exit 1`)
	f = newFixtureControl(t, "http://127.0.0.1:1", "", ctl)
	noteCall(t, f, "POST", "/api/engine/start", `{}`, http.StatusAccepted)
	if e := noteCall(t, f, "POST", "/api/engine/start", `{}`, http.StatusConflict); e["error"] != "busy" {
		t.Errorf("second start: %v", e)
	}
	if j := waitJob(t, f); j["state"] != "failed" || j["output"] != "no GPU found" {
		t.Errorf("failed start: %v", j)
	}
}

func TestEngineStateForPairedDevicesCarriesOnlyRunning(t *testing.T) {
	f := newFixtureControl(t, "http://127.0.0.1:1", "", nil)
	st := noteCall(t, f, "GET", "/api/engine/state", "", http.StatusOK)
	inner, _ := st["status"].(map[string]any)
	if st["control"] != false || inner["running"] != false || st["url"] != nil || len(inner) != 2 {
		t.Errorf("state: %v", st)
	}
}
