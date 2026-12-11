// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

type schedulerMock struct {
	srv       *httptest.Server
	sawClient string
	sawForce  string
	yielded   bool
}

func newSchedulerMock() *schedulerMock {
	m := &schedulerMock{}
	m.srv = httptest.NewServer(http.HandlerFunc(m.handle))
	return m
}

func (m *schedulerMock) handle(w http.ResponseWriter, r *http.Request) {
	switch r.URL.Path {
	case "/status":
		m.writeStatus(w)
	case "/admin/yield":
		m.yielded = true
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"status":"yielded","woken":1}`)
	case "/v1/chat/completions":
		m.handleChat(w, r)
	default:
		http.NotFound(w, r)
	}
}

func (m *schedulerMock) writeStatus(w http.ResponseWriter) {
	w.Header().Set("Content-Type", "application/json")
	waiting, owner := 1, "app"
	if m.yielded {
		waiting, owner = 0, "coding"
	}
	_ = json.NewEncoder(w).Encode(map[string]any{
		"status":         "ok",
		"n_ctx":          131072,
		"model":          "ornith-35b",
		"coding_active":  !m.yielded,
		"coding_model":   "coder-iq1_m",
		"coding_project": "tona",
		"scheduler": map[string]any{
			"co_resident":     false,
			"owner":           owner,
			"coding_active":   !m.yielded,
			"coding_waiting":  waiting,
			"waiting_since_s": 14.5,
			"waiting_model":   "coder-iq1_m",
			"auto_return_s":   30,
		},
	})
}

func (m *schedulerMock) handleChat(w http.ResponseWriter, r *http.Request) {
	m.sawClient = r.Header.Get("X-Tona-Client")
	m.sawForce = r.Header.Get("X-Tona-Force")
	if m.sawForce != "1" {
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("X-Tona-Error-Code", "coding_active")
		w.WriteHeader(http.StatusConflict)
		_, _ = io.WriteString(w, `{"error":{"type":"conflict_error","code":"coding_active","message":"Coding agent is active. Answering here unloads the coding model.","details":{"coding_active":true,"coding_model":"coder-iq1_m","coding_project":"tona","retry_after_ms":30000}}}`)
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"Answered cleanly.\"}}]}\n\ndata: [DONE]\n\n")
}

func TestSchedulerStatusYieldAndChatGuard(t *testing.T) {
	m := newSchedulerMock()
	defer m.srv.Close()
	f := newFixture(t, m.srv.URL, "")

	st := noteCall(t, f, "GET", "/api/status", "", http.StatusOK)
	sched, _ := st["scheduler"].(map[string]any)
	if sched == nil || sched["coding_waiting"] != float64(1) || sched["waiting_model"] != "coder-iq1_m" {
		t.Fatalf("unexpected scheduler status: %v", st)
	}

	chat, err := f.store.Create("Scheduler test")
	if err != nil {
		t.Fatal(err)
	}
	c409 := noteCall(t, f, "POST", "/api/chats/"+chat.ID+"/messages", `{"content":"Hello"}`, http.StatusConflict)
	if c409["error"] != "coding_active" || c409["coding_project"] != "tona" || m.sawClient != "app" {
		t.Fatalf("expected 409 coding_active with client=app: %v (%q)", c409, m.sawClient)
	}
	if gotChat, _ := f.store.Get(chat.ID); len(gotChat.Messages) != 0 {
		t.Fatalf("expected tentative user turn dropped on 409, got %d messages", len(gotChat.Messages))
	}

	res := f.do(t, f.api("POST", "/api/chats/"+chat.ID+"/messages", `{"content":"Hello","force":true}`))
	if res.Code != http.StatusOK || !strings.Contains(res.Body.String(), "Answered cleanly.") || m.sawForce != "1" {
		t.Fatalf("forced chat failed: %d force=%q %s", res.Code, m.sawForce, res.Body.String())
	}

	if yr := noteCall(t, f, "POST", "/api/engine/yield", `{}`, http.StatusOK); yr["status"] != "yielded" {
		t.Fatalf("yield response: %v", yr)
	}
	st2 := noteCall(t, f, "GET", "/api/status", "", http.StatusOK)
	if s2, _ := st2["scheduler"].(map[string]any); s2 == nil || s2["coding_waiting"] != float64(0) {
		t.Fatalf("expected cleared waiting state after yield: %v", st2)
	}
}

func TestEngineYieldErrorsAndGuard(t *testing.T) {
	f := newFixture(t, "http://127.0.0.1:1", "")
	req := f.api("POST", "/api/engine/yield", `{}`)
	req.Header.Del("X-Tona-App")
	if res := f.do(t, req); res.Code != http.StatusForbidden {
		t.Errorf("missing X-Tona-App: %d", res.Code)
	}
	if e := noteCall(t, f, "POST", "/api/engine/yield", `{}`, http.StatusServiceUnavailable); e["error"] != "engine_down" {
		t.Errorf("down engine yield: %v", e)
	}
	srv := httptest.NewServer(http.NotFoundHandler())
	defer srv.Close()
	f2 := newFixture(t, srv.URL, "")
	if e := noteCall(t, f2, "POST", "/api/engine/yield", `{}`, http.StatusNotImplemented); e["error"] != "yield_unsupported" {
		t.Errorf("unsupported yield: %v", e)
	}
}
