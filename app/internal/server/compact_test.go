// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/engine"
)

func TestEngineContextTooLongDetection(t *testing.T) {
	cases := []string{
		"prompt is too long: 9000 tokens > 8192 maximum",
		"This model's maximum context length is 4096 tokens. However, your messages resulted in 5120 tokens.",
		"context_length_exceeded: reduce prompt length",
	}
	for _, msg := range cases {
		err := &engine.HTTPError{Status: http.StatusBadRequest, Message: msg}
		if !err.ContextTooLong() || !errors.Is(err, engine.ErrContextTooLong) {
			t.Errorf("expected ErrContextTooLong for %q", msg)
		}
	}
	other := &engine.HTTPError{Status: http.StatusBadRequest, Message: "invalid temperature"}
	if other.ContextTooLong() || errors.Is(other, engine.ErrContextTooLong) {
		t.Error("unrelated 400 should not match ErrContextTooLong")
	}
}

func TestCompactEndpointAndPromptWindowSlicing(t *testing.T) {
	var seenMsgs []map[string]any
	eng := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Messages []map[string]any `json:"messages"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		seenMsgs = body.Messages
		w.Header().Set("Content-Type", "text/event-stream")
		if len(body.Messages) > 0 && body.Messages[0]["role"] == "system" &&
			strings.Contains(body.Messages[0]["content"].(string), "Summarize this conversation") {
			_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"- Decided on Rust\\n- Keep API strict\"}}]}\n\ndata: [DONE]\n\n"))
			return
		}
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"Continuing cleanly.\"}}]}\n\ndata: [DONE]\n\n"))
	}))
	defer eng.Close()

	f := newFixture(t, eng.URL, "")
	c, err := f.store.Create("Long chat")
	if err != nil {
		t.Fatal(err)
	}
	now := time.Now().UTC()
	for i := 0; i < 3; i++ {
		if _, err := f.store.Append(c.ID,
			chats.Message{Role: "user", Content: "Turn user " + string(rune('A'+i)), Time: now},
			chats.Message{Role: "assistant", Content: "Turn assistant " + string(rune('A'+i)), Time: now},
		); err != nil {
			t.Fatal(err)
		}
	}

	res := noteCall(t, f, "POST", "/api/chats/"+c.ID+"/compact", `{}`, http.StatusOK)
	if count, _ := res["compacted_count"].(float64); count != 4 {
		t.Fatalf("expected 4 compacted messages (6 - keepRecent 2), got %v", res)
	}
	if sum, _ := res["summary"].(string); !strings.Contains(sum, "Decided on Rust") {
		t.Fatalf("unexpected summary: %q", sum)
	}

	// Next turn sent to engine must start with the system summary + only post-compact messages (Turn C + new turn).
	msgRes := f.do(t, f.api("POST", "/api/chats/"+c.ID+"/messages", `{"content":"Final question"}`))
	if msgRes.Code != http.StatusOK {
		t.Fatalf("post-compact message failed: %d %s", msgRes.Code, msgRes.Body.String())
	}
	if len(seenMsgs) != 5 {
		t.Fatalf("expected 5 messages in LLM payload (chat system + summary + 2 kept + 1 new), got %d: %#v", len(seenMsgs), seenMsgs)
	}
	if seenMsgs[1]["role"] != "system" || !strings.Contains(seenMsgs[1]["content"].(string), "Decided on Rust") {
		t.Errorf("expected summary system message second, got %#v", seenMsgs[1])
	}
	if seenMsgs[2]["content"] != "Turn user C" {
		t.Errorf("expected pre-compact turns A/B excluded, got %#v", seenMsgs[2])
	}
}

func TestCompactErrorsAndContextOverflowSSE(t *testing.T) {
	// Engine down -> 503 on compact, empty chat -> 400 nothing_to_compact.
	fDown := newFixture(t, "http://127.0.0.1:1", "")
	emptyChat, _ := fDown.store.Create("Empty")
	if e := noteCall(t, fDown, "POST", "/api/chats/"+emptyChat.ID+"/compact", `{}`, http.StatusBadRequest); e["error"] != "nothing_to_compact" {
		t.Errorf("empty chat compact: %v", e)
	}
	_, _ = fDown.store.Append(emptyChat.ID,
		chats.Message{Role: "user", Content: "hi", Time: time.Now().UTC()},
		chats.Message{Role: "assistant", Content: "hello", Time: time.Now().UTC()},
	)
	if e := noteCall(t, fDown, "POST", "/api/chats/"+emptyChat.ID+"/compact", `{}`, http.StatusServiceUnavailable); e["error"] != "engine_down" {
		t.Errorf("engine down compact: %v", e)
	}

	// Overflow engine -> emits SSE event `context_too_long` and rolls back the unsent user turn.
	eng := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"error":{"message":"This model's maximum context length is 4096 tokens. However, your messages resulted in 5120 tokens."}}`))
	}))
	defer eng.Close()
	f := newFixture(t, eng.URL, "")
	c, _ := f.store.Create("Overflow")
	_, _ = f.store.Append(c.ID,
		chats.Message{Role: "user", Content: "earlier", Time: time.Now().UTC()},
		chats.Message{Role: "assistant", Content: "reply", Time: time.Now().UTC()},
	)
	res := f.do(t, f.api("POST", "/api/chats/"+c.ID+"/messages", `{"content":"too long now"}`))
	if res.Code != http.StatusOK || !strings.Contains(res.Body.String(), "event: context_too_long") {
		t.Fatalf("expected SSE context_too_long, got %d %q", res.Code, res.Body.String())
	}
	after, _ := f.store.Get(c.ID)
	if len(after.Messages) != 2 {
		t.Errorf("expected unsent user turn rolled back (2 messages), got %d", len(after.Messages))
	}
}
