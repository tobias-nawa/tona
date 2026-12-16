// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/chats"
)

// TestPairedRedactionContractVectors runs filterChatForPairedDevice against the golden vectors that the iOS and
// Android clients also read, so a local message, attachment, or quote and the compact summary after it stay hidden
// the same way on every platform.
func TestPairedRedactionContractVectors(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join(filepath.Dir(liveContractVectorPath(t)), "paired_redaction_vectors.json"))
	if err != nil {
		t.Fatal(err)
	}
	var doc struct {
		Cases []struct {
			Name     string          `json:"name"`
			Input    []chats.Message `json:"input"`
			Expected []chats.Message `json:"expected"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatal(err)
	}
	if len(doc.Cases) < 5 {
		t.Fatalf("expected at least 5 vector cases, got %d", len(doc.Cases))
	}
	s := &api{}
	for _, tc := range doc.Cases {
		t.Run(tc.Name, func(t *testing.T) {
			got := s.filterChatForPairedDevice(chats.Chat{Messages: tc.Input}).Messages
			gotJSON, _ := json.Marshal(got)
			wantJSON, _ := json.Marshal(tc.Expected)
			var g, w any
			_ = json.Unmarshal(gotJSON, &g)
			_ = json.Unmarshal(wantJSON, &w)
			if !reflect.DeepEqual(g, w) {
				t.Fatalf("redacted chat mismatch\ngot:  %s\nwant: %s", gotJSON, wantJSON)
			}
		})
	}
}
