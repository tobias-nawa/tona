// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"os"
	"path/filepath"
	"testing"
)

func TestHistoryDoesNotMutateOnSaveFailure(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "chat.json")
	h, err := OpenHistory(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := h.Add(Msg{Role: "user", Content: "first"}); err != nil {
		t.Fatal(err)
	}

	// Replace the history file with a non-empty directory so os.Rename fails cleanly even when running as root.
	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(path, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(path, "blocker"), []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}

	if err := h.Add(Msg{Role: "assistant", Content: "second"}); err == nil {
		t.Fatal("expected Add to fail when history file cannot be replaced")
	}
	if msgs := h.Messages(); len(msgs) != 1 || msgs[0].Content != "first" {
		t.Fatalf("Add mutated in-memory history on failure: %+v", msgs)
	}

	if err := h.DropLast(); err == nil {
		t.Fatal("expected DropLast to fail when history file cannot be replaced")
	}
	if msgs := h.Messages(); len(msgs) != 1 || msgs[0].Content != "first" {
		t.Fatalf("DropLast mutated in-memory history on failure: %+v", msgs)
	}

	if err := h.Reset(); err == nil {
		t.Fatal("expected Reset to fail when history file cannot be replaced")
	}
	if msgs := h.Messages(); len(msgs) != 1 || msgs[0].Content != "first" {
		t.Fatalf("Reset mutated in-memory history on failure: %+v", msgs)
	}
}
