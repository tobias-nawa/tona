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

func TestCompleteJSONBoundsTheAnswerByTheTextAndSchemaItReads(t *testing.T) {
	var sent map[string]any
	reply := `{"choices":[{"message":{"content":"{}"},"finish_reason":"stop"}]}`
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(b, &sent)
		_, _ = io.WriteString(w, reply)
	}))
	defer srv.Close()
	c, err := New(srv.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	schema := []byte(`{"type":"object"}`)
	msgs := []Message{{Role: "system", Content: "abc"}, {Role: "user", Content: "defgh"}}
	if _, err := c.CompleteJSON(context.Background(), msgs, "n", schema); err != nil {
		t.Fatal(err)
	}
	if want := float64(len(schema) + 3 + 5); sent["max_tokens"] != want {
		t.Fatalf("max_tokens = %v, want %v (schema bytes plus message bytes)", sent["max_tokens"], want)
	}
	// An answer that ended at the budget is cut JSON: say so, do not hand a half document on
	reply = `{"choices":[{"message":{"content":"{\"tags\":[\"a\",\"a\","},"finish_reason":"length"}]}`
	if _, err := c.CompleteJSON(context.Background(), msgs, "n", schema); !errors.Is(err, ErrAnswerCut) {
		t.Fatalf("err = %v, want ErrAnswerCut", err)
	}
	// Without a budget (plain Complete) a length ending is the context end and the text stays
	if got, err := c.Complete(context.Background(), msgs); err != nil || got == "" {
		t.Fatalf("Complete got %q, %v", got, err)
	}
}
