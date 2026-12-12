// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"unicode/utf8"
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

func TestHistoryAddClipsContentOnUTF8Boundary(t *testing.T) {
	cases := []struct {
		name      string
		prefixLen int
		straddle  string
	}{
		{name: "3-byte euro", prefixLen: maxContent - 1, straddle: "€"},
		{name: "4-byte emoji", prefixLen: maxContent - 2, straddle: "😀"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "chat.json")
			h, err := OpenHistory(path)
			if err != nil {
				t.Fatal(err)
			}
			prefix := strings.Repeat("a", tc.prefixLen)
			if err := h.Add(Msg{Role: "user", Content: prefix + tc.straddle + "tail"}); err != nil {
				t.Fatal(err)
			}
			for _, label := range []string{"memory", "reopened"} {
				cur := h
				if label == "reopened" {
					cur, err = OpenHistory(path)
					if err != nil {
						t.Fatal(err)
					}
				}
				msgs := cur.Messages()
				if len(msgs) != 1 {
					t.Fatalf("%s: len(msgs) = %d; want 1", label, len(msgs))
				}
				out := msgs[0].Content
				if len(out) > maxContent || !utf8.ValidString(out) || strings.ContainsRune(out, '\uFFFD') {
					t.Fatalf("%s: invalid clipped UTF-8 len=%d valid=%v", label, len(out), utf8.ValidString(out))
				}
				if out != prefix {
					t.Fatalf("%s: clipped len=%d; want %d", label, len(out), len(prefix))
				}
			}
		})
	}
}
