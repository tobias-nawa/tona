// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"net/http"
	"strings"
	"testing"
)

func TestNotesChatStreamsAndStores(t *testing.T) {
	fe := newFakeEngine(t, "data: {\"choices\":[{\"delta\":{\"content\":\"Hello there.\"}}]}\n\ndata: [DONE]\n\n")
	f := newFixture(t, fe.URL, "")
	res := f.do(t, f.api("POST", "/api/notes/chat", `{"page":"","content":"Hi"}`))
	if res.Code != http.StatusOK || !strings.HasPrefix(res.Header().Get("Content-Type"), "text/event-stream") {
		t.Fatalf("send: %d %s", res.Code, res.Header().Get("Content-Type"))
	}
	out := res.Body.String()
	for _, want := range []string{"event: delta\ndata: {\"reasoning\":\"\",\"text\":\"Hello there.\"}", "event: done"} {
		if !strings.Contains(out, want) {
			t.Errorf("stream lacks %q:\n%s", want, out)
		}
	}
	if !strings.Contains(fe.body, `"tools":[`) || !strings.Contains(fe.body, "notes assistant") {
		t.Errorf("engine request: %s", fe.body)
	}
	msgs := noteCall(t, f, "GET", "/api/notes/chat", "", http.StatusOK)["messages"].([]any)
	if len(msgs) != 2 {
		t.Errorf("messages: %v", msgs)
	}
	f.do(t, f.api("POST", "/api/notes/chat/reset", `{}`))
	if msgs := noteCall(t, f, "GET", "/api/notes/chat", "", http.StatusOK)["messages"].([]any); len(msgs) != 0 {
		t.Errorf("after reset: %v", msgs)
	}
}

func TestNotesChatEngineDownAndBadInput(t *testing.T) {
	f := newFixture(t, "http://127.0.0.1:"+closedPort(t), "")
	if res := f.do(t, f.api("POST", "/api/notes/chat", `{"page":"","content":"Hi"}`)); res.Code != http.StatusServiceUnavailable {
		t.Errorf("engine down: %d %s", res.Code, res.Body)
	}
	noteCall(t, f, "POST", "/api/notes/chat", `{"page":"","content":"   "}`, http.StatusBadRequest)
	noteCall(t, f, "POST", "/api/notes/chat", `{"page":"","content":"x","tools":[]}`, http.StatusBadRequest)
	noteCall(t, f, "POST", "/api/notes/chat/answer", `{"id":"nope","allow":true}`, http.StatusNotFound)
	noteCall(t, f, "POST", "/api/notes/undo-task", `{"task":""}`, http.StatusBadRequest)
	noteCall(t, f, "POST", "/api/notes/undo-task", `{"task":"zzz"}`, http.StatusNotFound)
	if msgs := noteCall(t, f, "GET", "/api/notes/chat", "", http.StatusOK)["messages"].([]any); len(msgs) != 0 {
		t.Errorf("a request that never reached the model leaves no turn: %v", msgs)
	}
}

func TestNotesChatRoutesNeedEveryCheck(t *testing.T) {
	fe := newFakeEngine(t, "data: [DONE]\n\n")
	f := newFixture(t, fe.URL, "")
	routes := []struct{ method, path, body string }{
		{"GET", "/api/notes/chat", ""}, {"POST", "/api/notes/chat", `{"page":"","content":"x"}`},
		{"POST", "/api/notes/chat/answer", `{"id":"a","allow":true}`}, {"POST", "/api/notes/chat/reset", `{}`},
		{"POST", "/api/notes/undo-task", `{"task":"t"}`},
	}
	for _, r := range routes {
		req := f.api(r.method, r.path, r.body)
		req.Header.Del("Cookie")
		if res := f.do(t, req); res.Code != http.StatusUnauthorized {
			t.Errorf("%s %s without a session: %d", r.method, r.path, res.Code)
		}
		for name, change := range map[string]func(*http.Request){
			"foreign origin": func(q *http.Request) { q.Header.Set("Origin", "https://attacker.example") },
			"no app header":  func(q *http.Request) { q.Header.Del("X-Tona-App") },
			"cross-site":     func(q *http.Request) { q.Header.Set("Sec-Fetch-Site", "cross-site") },
			"wrong host":     func(q *http.Request) { q.Host = "attacker.example:8667" },
		} {
			req := f.api(r.method, r.path, r.body)
			change(req)
			if res := f.do(t, req); res.Code != http.StatusForbidden {
				t.Errorf("%s %s, %s: %d", r.method, r.path, name, res.Code)
			}
		}
	}
	if fe.body != "" {
		t.Error("the engine was asked for a refused request")
	}
}

func TestNotesChatResetScopedByPage(t *testing.T) {
	fe := newFakeEngine(t, "data: {\"choices\":[{\"delta\":{\"content\":\"Noted.\"}}]}\n\ndata: [DONE]\n\n")
	f := newFixture(t, fe.URL, "")
	noteCall(t, f, "POST", "/api/notes/pages", `{"parent":"","name":"Public","text":"Shared note."}`, http.StatusCreated)
	noteCall(t, f, "POST", "/api/notes/pages", `{"parent":"","name":"PrivateA","text":"Local A."}`, http.StatusCreated)
	noteCall(t, f, "POST", "/api/notes/pages", `{"parent":"","name":"PrivateB","text":"Local B."}`, http.StatusCreated)
	noteCall(t, f, "PATCH", "/api/notes/scope?path=PrivateA", `{"scope":"local"}`, http.StatusOK)
	noteCall(t, f, "PATCH", "/api/notes/scope?path=PrivateB", `{"scope":"local"}`, http.StatusOK)

	for _, req := range []string{
		`{"page":"Public","content":"Shared question"}`,
		`{"page":"PrivateA","content":"Local alpha question"}`,
		`{"page":"PrivateB","content":"Local beta question"}`,
	} {
		if res := f.do(t, f.api("POST", "/api/notes/chat", req)); res.Code != http.StatusOK {
			t.Fatalf("chat %s: %d %s", req, res.Code, res.Body)
		}
	}

	hasContent := func(page, want string) bool {
		t.Helper()
		url := "/api/notes/chat"
		if page != "" {
			url += "?page=" + page
		}
		msgs := noteCall(t, f, "GET", url, "", http.StatusOK)["messages"].([]any)
		for _, raw := range msgs {
			if m, ok := raw.(map[string]any); ok && m["content"] == want {
				return true
			}
		}
		return false
	}

	// Resetting a local note clears only that local note's thread; shared and other local chats remain.
	if res := f.do(t, f.api("POST", "/api/notes/chat/reset", `{"page":"PrivateA"}`)); res.Code != http.StatusNoContent {
		t.Fatalf("reset PrivateA: %d %s", res.Code, res.Body)
	}
	if hasContent("PrivateA", "Local alpha question") {
		t.Fatal("PrivateA local turn survived reset")
	}
	if !hasContent("Public", "Shared question") || !hasContent("", "Shared question") {
		t.Fatal("resetting PrivateA wiped shared notes chat")
	}
	if !hasContent("PrivateB", "Local beta question") {
		t.Fatal("resetting PrivateA wiped PrivateB local chat")
	}

	// Resetting a shared note clears only shared turns; remaining local note chats stay intact.
	if res := f.do(t, f.api("POST", "/api/notes/chat/reset", `{"page":"Public"}`)); res.Code != http.StatusNoContent {
		t.Fatalf("reset Public: %d %s", res.Code, res.Body)
	}
	if hasContent("Public", "Shared question") || hasContent("", "Shared question") {
		t.Fatal("shared turn survived reset on Public")
	}
	if !hasContent("PrivateB", "Local beta question") {
		t.Fatal("resetting shared chat wiped PrivateB local chat")
	}

	// Query parameter fallback also scopes reset to the requested local page.
	if res := f.do(t, f.api("POST", "/api/notes/chat/reset?page=PrivateB", `{}`)); res.Code != http.StatusNoContent {
		t.Fatalf("reset PrivateB via query: %d %s", res.Code, res.Body)
	}
	if hasContent("PrivateB", "Local beta question") {
		t.Fatal("PrivateB turn survived query-scoped reset")
	}
}
