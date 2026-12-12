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
	"unicode/utf8"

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

func TestCompactHandshakeSkipsWhenEngineLookbackEnabled(t *testing.T) {
	var chatCalls int
	engOn := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/status" {
			_, _ = w.Write([]byte(`{"ready":true,"n_ctx":32768,"lookback":{"mode":"auto","enabled":true}}`))
			return
		}
		chatCalls++
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"error":{"message":"prompt is too long: 40000 tokens > 32768 maximum"}}`))
	}))
	defer engOn.Close()

	fOn := newFixture(t, engOn.URL, "")
	cOn, err := fOn.store.Create("Engine lookback chat")
	if err != nil {
		t.Fatal(err)
	}
	ts := time.Now().UTC()
	for i := 0; i < 3; i++ {
		if _, err := fOn.store.Append(cOn.ID,
			chats.Message{Role: "user", Content: "Question " + string(rune('A'+i)), Time: ts},
			chats.Message{Role: "assistant", Content: "Answer " + string(rune('A'+i)), Time: ts},
		); err != nil {
			t.Fatal(err)
		}
	}
	res := noteCall(t, fOn, "POST", "/api/chats/"+cOn.ID+"/compact", `{}`, http.StatusOK)
	if skipped, _ := res["skipped"].(bool); !skipped {
		t.Fatalf("expected skipped=true when engine lookback enabled, got %v", res)
	}
	if count, _ := res["compacted_count"].(float64); count != 0 {
		t.Fatalf("expected compacted_count=0 when skipped, got %v", res)
	}
	if managedBy, _ := res["managed_by"].(string); managedBy != "engine" {
		t.Fatalf("expected managed_by=engine, got %v", res)
	}
	if chatCalls != 0 {
		t.Fatalf("expected 0 LLM calls when lookback enabled, got %d", chatCalls)
	}
	stored, _ := fOn.store.Get(cOn.ID)
	for _, m := range stored.Messages {
		if m.Role == chats.RoleCompact {
			t.Fatalf("client must not insert RoleCompact when engine lookback is enabled")
		}
	}
	sseRes := fOn.do(t, fOn.api("POST", "/api/chats/"+cOn.ID+"/messages", `{"content":"overflow test"}`))
	if sseRes.Code != http.StatusOK || !strings.Contains(sseRes.Body.String(), `"lookback_enabled":true`) {
		t.Fatalf("expected lookback_enabled:true in context_too_long SSE, got %d %q", sseRes.Code, sseRes.Body.String())
	}
}

func TestCompactHandshakeRunsFallbackWhenDisabled(t *testing.T) {
	engOff := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/status" {
			_, _ = w.Write([]byte(`{"ready":true,"n_ctx":32768,"lookback":{"mode":"off","enabled":false}}`))
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"- Fallback summary\"}}]}\n\ndata: [DONE]\n\n"))
	}))
	defer engOff.Close()

	fOff := newFixture(t, engOff.URL, "")
	cOff, err := fOff.store.Create("Fallback chat")
	if err != nil {
		t.Fatal(err)
	}
	ts := time.Now().UTC()
	for i := 0; i < 3; i++ {
		if _, err := fOff.store.Append(cOff.ID,
			chats.Message{Role: "user", Content: "Turn " + string(rune('A'+i)), Time: ts},
			chats.Message{Role: "assistant", Content: "Reply " + string(rune('A'+i)), Time: ts},
		); err != nil {
			t.Fatal(err)
		}
	}
	fb := noteCall(t, fOff, "POST", "/api/chats/"+cOff.ID+"/compact", `{}`, http.StatusOK)
	if skipped, _ := fb["skipped"].(bool); skipped {
		t.Fatalf("expected fallback compaction when lookback disabled, got %v", fb)
	}
	if count, _ := fb["compacted_count"].(float64); count != 4 {
		t.Fatalf("expected compacted_count=4 in fallback mode, got %v", fb)
	}
}

func TestSummarizeTurnsClipsUTF8OnBoundary(t *testing.T) {
	cases := []struct {
		name     string
		tailGap  int
		straddle string
	}{
		{name: "3-byte euro", tailGap: 1, straddle: "€"},
		{name: "4-byte emoji", tailGap: 2, straddle: "😀"},
	}
	const header = "Conversation to summarize:\n"
	const linePrefix = "user: "
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var gotTranscript string
			eng := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var body struct {
					Messages []struct {
						Role    string `json:"role"`
						Content string `json:"content"`
					} `json:"messages"`
				}
				_ = json.NewDecoder(r.Body).Decode(&body)
				if len(body.Messages) >= 2 {
					gotTranscript = body.Messages[1].Content
				}
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"- ok\"}}]}\n\ndata: [DONE]\n\n"))
			}))
			defer eng.Close()

			cli, err := engine.New(eng.URL, "")
			if err != nil {
				t.Fatalf("engine.New: %v", err)
			}
			s := &api{cfg: Config{Engine: cli}}
			prefixLen := maxCompactInput - len(header) - len(linePrefix) - tc.tailGap
			content := strings.Repeat("a", prefixLen) + tc.straddle + "tail"
			if _, err := s.summarizeTurns(t.Context(), "", []chats.Message{{Role: "user", Content: content}}); err != nil {
				t.Fatalf("summarizeTurns failed: %v", err)
			}
			if len(gotTranscript) > maxCompactInput || !utf8.ValidString(gotTranscript) || strings.ContainsRune(gotTranscript, '\uFFFD') {
				t.Fatalf("transcript invalid UTF-8 len=%d valid=%v", len(gotTranscript), utf8.ValidString(gotTranscript))
			}
			want := header + linePrefix + strings.Repeat("a", prefixLen)
			if gotTranscript != want {
				t.Fatalf("transcript len=%d; want %d", len(gotTranscript), len(want))
			}
		})
	}
}
