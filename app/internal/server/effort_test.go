// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"encoding/json"
	"net/http"
	"strings"
	"testing"
)

func TestSendMessageReasoningEffortForwarding(t *testing.T) {
	sse := "data: {\"choices\":[{\"delta\":{\"content\":\"done\"}}]}\n\ndata: [DONE]\n\n"
	eng := newFakeEngine(t, sse)
	f := newFixture(t, eng.URL, "")

	chat, err := f.store.Create("Effort test")
	if err != nil {
		t.Fatal(err)
	}

	cases := []struct {
		send string
		want string
	}{
		{"off", "none"},
		{"none", "none"},
		{"low", "low"},
		{"medium", "medium"},
		{"high", "high"},
	}
	for _, tc := range cases {
		body := `{"content":"Check effort","reasoning_effort":"` + tc.send + `"}`
		rec := f.do(t, f.api(http.MethodPost, "/api/chats/"+chat.ID+"/messages", body))
		if rec.Code != http.StatusOK {
			t.Fatalf("effort %q: status %d %s", tc.send, rec.Code, rec.Body.String())
		}
		var req map[string]any
		if err := json.Unmarshal([]byte(eng.body), &req); err != nil {
			t.Fatalf("effort %q: invalid engine JSON: %v", tc.send, err)
		}
		if req["reasoning_effort"] != tc.want {
			t.Errorf("effort %q: engine received reasoning_effort=%v, want %q", tc.send, req["reasoning_effort"], tc.want)
		}
	}

	// Omitting reasoning_effort keeps default behavior (field absent from engine payload).
	rec := f.do(t, f.api(http.MethodPost, "/api/chats/"+chat.ID+"/messages", `{"content":"Default effort"}`))
	if rec.Code != http.StatusOK {
		t.Fatalf("default effort: status %d %s", rec.Code, rec.Body.String())
	}
	var req map[string]any
	if err := json.Unmarshal([]byte(eng.body), &req); err != nil {
		t.Fatalf("default effort: invalid engine JSON: %v", err)
	}
	if _, exists := req["reasoning_effort"]; exists {
		t.Errorf("default effort: expected reasoning_effort omitted, got %v", req["reasoning_effort"])
	}
}

func TestSendMessageRejectsInvalidReasoningEffort(t *testing.T) {
	sse := "data: {\"choices\":[{\"delta\":{\"content\":\"done\"}}]}\n\ndata: [DONE]\n\n"
	eng := newFakeEngine(t, sse)
	f := newFixture(t, eng.URL, "")

	chat, err := f.store.Create("Invalid effort")
	if err != nil {
		t.Fatal(err)
	}
	rec := f.do(t, f.api(http.MethodPost, "/api/chats/"+chat.ID+"/messages", `{"content":"Hi","reasoning_effort":"max"}`))
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 for invalid reasoning_effort, got %d %s", rec.Code, rec.Body.String())
	}
	if !strings.Contains(rec.Body.String(), `"bad_effort"`) {
		t.Errorf("expected bad_effort error code, got %s", rec.Body.String())
	}
	if eng.body != "" {
		t.Errorf("expected engine not to be called on invalid effort, got %s", eng.body)
	}
	saved, err := f.store.Get(chat.ID)
	if err != nil {
		t.Fatal(err)
	}
	if len(saved.Messages) != 0 {
		t.Errorf("expected no user message stored on invalid effort, got %d messages", len(saved.Messages))
	}
}
