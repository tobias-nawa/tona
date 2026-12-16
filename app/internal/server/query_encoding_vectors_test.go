// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"encoding/json"
	"net/url"
	"os"
	"path/filepath"
	"testing"
)

// TestQueryEncodingVectors pins how the server reads query values: ParseQuery turns a literal '+' into a
// space, so mobile clients must send '+' as %2B. The same vectors run in the iOS and Android tests.
func TestQueryEncodingVectors(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("..", "..", "..", "data", "contracts", "vectors", "query_encoding_vectors.json"))
	if err != nil {
		t.Fatalf("read vectors: %v", err)
	}
	var vec struct {
		Cases []struct {
			Name    string `json:"name"`
			Raw     string `json:"raw"`
			Encoded string `json:"encoded"`
			Decoded string `json:"decoded"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(raw, &vec); err != nil {
		t.Fatalf("decode vectors: %v", err)
	}
	if len(vec.Cases) == 0 {
		t.Fatal("no cases")
	}
	for _, c := range vec.Cases {
		t.Run(c.Name, func(t *testing.T) {
			if c.Raw != c.Decoded {
				t.Fatalf("raw %q and decoded %q must match", c.Raw, c.Decoded)
			}
			q, err := url.ParseQuery("name=" + c.Encoded)
			if err != nil {
				t.Fatalf("ParseQuery(%q): %v", c.Encoded, err)
			}
			if got := q.Get("name"); got != c.Decoded {
				t.Fatalf("ParseQuery(%q) = %q, want %q", c.Encoded, got, c.Decoded)
			}
		})
	}
	// A client that leaves '+' literal changes the value; this is the bug the vectors guard against.
	q, _ := url.ParseQuery("name=a+b")
	if q.Get("name") != "a b" {
		t.Fatalf("expected '+' to decode as a space, got %q", q.Get("name"))
	}
}
