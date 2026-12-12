// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package chats

import (
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"
	"unicode/utf8"
)

func open(t *testing.T) (*Store, string) {
	t.Helper()
	dir := filepath.Join(t.TempDir(), "chats")
	s, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	tick := time.Date(2026, 11, 29, 12, 0, 0, 0, time.UTC)
	s.now = func() time.Time {
		tick = tick.Add(time.Second)
		return tick
	}
	return s, dir
}

func TestCreateAppendList(t *testing.T) {
	s, _ := open(t)
	a, err := s.Create("")
	if err != nil {
		t.Fatal(err)
	}
	b, _ := s.Create("Second")
	if a.Title != DefaultTitle || b.Title != "Second" {
		t.Fatalf("titles %q %q", a.Title, b.Title)
	}
	if _, err := s.Append(a.ID, Message{Role: "user", Content: "How do I  match\nbank statements?"}); err != nil {
		t.Fatal(err)
	}
	got, err := s.Get(a.ID)
	if err != nil || got.Title != "How do I match bank statements?" || len(got.Messages) != 1 {
		t.Fatalf("after append: %+v, %v", got, err)
	}
	if l := s.List(); len(l) != 2 || l[0].ID != a.ID {
		t.Errorf("list order: %+v", l)
	}
}

func TestRenameDeleteReopen(t *testing.T) {
	s, dir := open(t)
	a, _ := s.Create("")
	b, _ := s.Create("Second")
	if m, err := s.Rename(b.ID, "  Renamed  "); err != nil || m.Title != "Renamed" {
		t.Errorf("rename: %+v, %v", m, err)
	}
	if err := s.Delete(a.ID); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dir, a.ID+".json")); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("file left after delete: %v", err)
	}
	if _, err := s.Get(a.ID); !errors.Is(err, ErrNotFound) {
		t.Errorf("get after delete: %v", err)
	}
	again, err := Open(dir)
	if err != nil || len(again.List()) != 1 || again.List()[0].Title != "Renamed" {
		t.Errorf("reopen: %+v, %v", again.List(), err)
	}
}

func TestModes(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("no mode bits on Windows")
	}
	s, dir := open(t)
	c, _ := s.Create("x")
	if info, _ := os.Stat(dir); info.Mode().Perm() != 0o700 {
		t.Errorf("directory mode %o", info.Mode().Perm())
	}
	if info, _ := os.Stat(filepath.Join(dir, c.ID+".json")); info.Mode().Perm() != 0o600 {
		t.Errorf("file mode %o", info.Mode().Perm())
	}
}

func TestIDsNeverBecomePaths(t *testing.T) {
	s, dir := open(t)
	secret := filepath.Join(filepath.Dir(dir), "secret.json")
	if err := os.WriteFile(secret, []byte(`{"id":"../secret"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	for _, id := range []string{"../secret", "..", "", "ABCDEF00112233445566778899aabbcc", strings.Repeat("a", 33)} {
		if _, err := s.Get(id); !errors.Is(err, ErrNotFound) {
			t.Errorf("Get(%q): %v", id, err)
		}
		if err := s.Delete(id); !errors.Is(err, ErrNotFound) {
			t.Errorf("Delete(%q): %v", id, err)
		}
	}
	if _, err := os.Stat(secret); err != nil {
		t.Errorf("file outside the store touched: %v", err)
	}
}

func TestLimitsAndValidation(t *testing.T) {
	s, _ := open(t)
	c, _ := s.Create("x")
	if _, err := s.Append(c.ID, Message{Role: "user", Content: strings.Repeat("a", MaxContent+1)}); !errors.Is(err, ErrTooLarge) {
		t.Errorf("big message: %v", err)
	}
	if _, err := s.Append(c.ID, Message{Role: "system", Content: "x"}); !errors.Is(err, ErrInvalid) {
		t.Errorf("system role: %v", err)
	}
	for _, title := range []string{"", "   ", "a\x00b", "a‮b", strings.Repeat("é", MaxTitle+1), "\xff"} {
		if _, err := s.Rename(c.ID, title); !errors.Is(err, ErrInvalid) {
			t.Errorf("Rename(%q): %v", title, err)
		}
	}
	if _, err := s.Rename(c.ID, strings.Repeat("é", MaxTitle)); err != nil {
		t.Errorf("title at the limit: %v", err)
	}
}

func TestDamagedFileIsSkippedAndKept(t *testing.T) {
	s, dir := open(t)
	good, _ := s.Create("good")
	bad := filepath.Join(dir, "0123456789abcdef0123456789abcdef.json")
	if err := os.WriteFile(bad, []byte("{broken"), 0o600); err != nil {
		t.Fatal(err)
	}
	again, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	if l := again.List(); len(l) != 1 || l[0].ID != good.ID || len(again.Skipped) != 1 {
		t.Errorf("list %+v, skipped %v", l, again.Skipped)
	}
	if _, err := os.Stat(bad); err != nil {
		t.Errorf("damaged file removed: %v", err)
	}
}

func TestTitleFrom(t *testing.T) {
	long := strings.Repeat("word ", 30)
	if got := TitleFrom(long); len(got) > 60 || strings.HasSuffix(got, " ") || !strings.HasPrefix(got, "word word") {
		t.Errorf("TitleFrom(long) = %q", got)
	}
	if got := TitleFrom(strings.Repeat("x", 100)); len([]rune(got)) != 60 {
		t.Errorf("one long word: %q", got)
	}
}

func TestCitationsPersistAndRemainOptional(t *testing.T) {
	s, dir := open(t)
	c, err := s.Create("Cited chat")
	if err != nil {
		t.Fatal(err)
	}
	cites := []Citation{
		{Kind: "document", ID: "doc_0123456789abcdef", Title: "Electricity Invoice March 2025", Page: 2},
		{Kind: "note", ID: "Home/Garden", Title: "Home/Garden"},
	}
	if _, err := s.Append(c.ID,
		Message{Role: "user", Content: "Summarize invoice and garden note"},
		Message{Role: "assistant", Content: "Done.", Citations: cites},
		Message{Role: "assistant", Content: "Plain reply."},
	); err != nil {
		t.Fatal(err)
	}
	reopened, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	got, err := reopened.Get(c.ID)
	if err != nil {
		t.Fatal(err)
	}
	if len(got.Messages) != 3 || len(got.Messages[1].Citations) != 2 {
		t.Fatalf("persisted citations missing: %+v", got.Messages)
	}
	if got.Messages[1].Citations[0] != cites[0] || got.Messages[1].Citations[1] != cites[1] {
		t.Fatalf("citations mismatch: got %+v, want %+v", got.Messages[1].Citations, cites)
	}
	if len(got.Messages[2].Citations) != 0 {
		t.Fatalf("plain message must have no citations: %+v", got.Messages[2].Citations)
	}
	raw, err := os.ReadFile(filepath.Join(dir, c.ID+".json"))
	if err != nil {
		t.Fatal(err)
	}
	// Plain messages omit "citations" due to omitempty.
	if strings.Count(string(raw), `"citations"`) != 1 {
		t.Fatalf("expected exactly one citations field in JSON: %s", raw)
	}
}

func TestClipMessageToBudget(t *testing.T) {
	s, _ := open(t)
	c, err := s.Create("budget")
	if err != nil {
		t.Fatal(err)
	}

	content := strings.Repeat("€", (100<<10)/3)
	reasoning := strings.Repeat("\u00e4", (200<<10)/2)
	msg := Message{Role: "assistant", Content: content, Reasoning: reasoning}
	if !ClipMessageToBudget(&msg, MaxContent) {
		t.Fatal("expected over-budget message to be clipped")
	}
	if !msg.Stopped || !utf8.ValidString(msg.Content) || !utf8.ValidString(msg.Reasoning) {
		t.Fatalf("invalid clipped message: stopped=%v validContent=%v validReasoning=%v",
			msg.Stopped, utf8.ValidString(msg.Content), utf8.ValidString(msg.Reasoning))
	}
	if msg.Content != content || len(msg.Content)+len(msg.Reasoning) > MaxContent {
		t.Fatalf("unexpected clipped sizes: content=%d reasoning=%d limit=%d", len(msg.Content), len(msg.Reasoning), MaxContent)
	}
	if _, err := s.Append(c.ID, msg); err != nil {
		t.Fatalf("Append failed after ClipMessageToBudget: %v", err)
	}

	bigContent := Message{Role: "assistant", Content: strings.Repeat("€", MaxContent), Reasoning: "extra"}
	if !ClipMessageToBudget(&bigContent, MaxContent) {
		t.Fatal("expected oversized content to be clipped")
	}
	if !bigContent.Stopped || !utf8.ValidString(bigContent.Content) || len(bigContent.Content)+len(bigContent.Reasoning) > MaxContent {
		t.Fatalf("invalid oversized content clip: len=%d+%d", len(bigContent.Content), len(bigContent.Reasoning))
	}
	if _, err := s.Append(c.ID, bigContent); err != nil {
		t.Fatalf("Append oversized content failed: %v", err)
	}
}
