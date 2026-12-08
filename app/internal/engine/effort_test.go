// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package engine

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestParseReasoningEffort(t *testing.T) {
	cases := []struct {
		in   string
		want string
		ok   bool
	}{
		{"", "", true},
		{"off", EffortNone, true},
		{"OFF", EffortNone, true},
		{"none", EffortNone, true},
		{" low ", EffortLow, true},
		{"medium", EffortMedium, true},
		{"High", EffortHigh, true},
		{"extreme", "", false},
		{"minimal", "", false},
		{"max", "", false},
	}
	for _, tc := range cases {
		got, err := ParseReasoningEffort(tc.in)
		if tc.ok {
			if err != nil || got != tc.want {
				t.Errorf("ParseReasoningEffort(%q) = (%q, %v), want (%q, nil)", tc.in, got, err, tc.want)
			}
			continue
		}
		if !errors.Is(err, ErrInvalidEffort) {
			t.Errorf("ParseReasoningEffort(%q) err = %v, want ErrInvalidEffort", tc.in, err)
		}
	}
}

func TestWithReasoningEffortPayload(t *testing.T) {
	var gotBody map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		gotBody = nil
		if err := json.Unmarshal(raw, &gotBody); err != nil {
			t.Errorf("invalid JSON: %v", err)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\ndata: [DONE]\n\n")
	}))
	defer srv.Close()

	base, err := New(srv.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := base.WithReasoningEffort("turbo"); !errors.Is(err, ErrInvalidEffort) {
		t.Fatalf("expected ErrInvalidEffort for invalid value, got %v", err)
	}

	// Default client omits reasoning_effort when unset.
	st, err := base.Chat(context.Background(), []Message{{Role: "user", Content: "hi"}})
	if err != nil {
		t.Fatal(err)
	}
	st.Close()
	if _, exists := gotBody["reasoning_effort"]; exists {
		t.Fatalf("expected reasoning_effort omitted by default, got %v", gotBody["reasoning_effort"])
	}

	for _, tc := range []struct{ in, want string }{
		{"off", EffortNone},
		{"none", EffortNone},
		{"low", EffortLow},
		{"medium", EffortMedium},
		{"high", EffortHigh},
	} {
		cl, err := base.WithReasoningEffort(tc.in)
		if err != nil {
			t.Fatalf("WithReasoningEffort(%q): %v", tc.in, err)
		}
		st, err := cl.Chat(context.Background(), []Message{{Role: "user", Content: "hi"}})
		if err != nil {
			t.Fatalf("Chat(%q): %v", tc.in, err)
		}
		st.Close()
		if gotBody["reasoning_effort"] != tc.want {
			t.Errorf("WithReasoningEffort(%q) sent reasoning_effort=%v, want %q", tc.in, gotBody["reasoning_effort"], tc.want)
		}
	}

	// Context value overrides client default cleanly for a single turn.
	cl, err := base.WithReasoningEffort(EffortLow)
	if err != nil {
		t.Fatal(err)
	}
	ctx := WithReasoningEffortContext(context.Background(), EffortHigh)
	st, err = cl.Chat(ctx, []Message{{Role: "user", Content: "hi"}})
	if err != nil {
		t.Fatal(err)
	}
	st.Close()
	if gotBody["reasoning_effort"] != EffortHigh {
		t.Errorf("context override sent reasoning_effort=%v, want %q", gotBody["reasoning_effort"], EffortHigh)
	}
}
