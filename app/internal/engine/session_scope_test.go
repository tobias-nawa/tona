// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package engine

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
)

func TestWithScopedSessionIDAndSuppression(t *testing.T) {
	var mu sync.Mutex
	var seen []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		seen = append(seen, r.Header.Get("X-Tona-Session"))
		mu.Unlock()
		b, _ := io.ReadAll(r.Body)
		if strings.Contains(string(b), `"stream":false`) {
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"choices":[{"message":{"role":"assistant","content":"ok"}}]}`)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n")
	}))
	defer srv.Close()

	c, err := New(srv.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	cases := []struct {
		name     string
		ctx      context.Context
		complete bool
		want     string
	}{
		{"shared_chat", WithScopedSessionID(context.Background(), "tona-chat-1", false), false, "tona-chat-1"},
		{"local_chat", WithScopedSessionID(context.Background(), "tona-chat-1", true), false, ""},
		{"local_complete", WithScopedSessionID(context.Background(), "tona-doc-9", true), true, ""},
		{"suppress_overrides_prior", WithoutSessionID(WithSessionID(context.Background(), "tona-chat-2")), false, ""},
		{"with_session_cannot_override_suppress", WithSessionID(WithoutSessionID(context.Background()), "tona-chat-3"), false, ""},
		{"with_scoped_cannot_override_suppress", WithScopedSessionID(WithoutSessionID(context.Background()), "tona-chat-4", false), true, ""},
	}
	for _, tc := range cases {
		if tc.complete {
			if _, err := c.Complete(tc.ctx, []Message{{Role: "user", Content: tc.name}}); err != nil {
				t.Fatalf("%s: %v", tc.name, err)
			}
			continue
		}
		st, err := c.Chat(tc.ctx, []Message{{Role: "user", Content: tc.name}})
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		st.Close()
	}

	mu.Lock()
	got := append([]string(nil), seen...)
	mu.Unlock()
	if len(got) != len(cases) {
		t.Fatalf("got %d calls (%v), want %d", len(got), got, len(cases))
	}
	for i, tc := range cases {
		if got[i] != tc.want {
			t.Errorf("%s: X-Tona-Session = %q, want %q", tc.name, got[i], tc.want)
		}
	}
}
