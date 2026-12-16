// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package canvas

import (
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

const chat = "0123456789abcdef0123456789abcdef"

func open(t *testing.T) (*Store, string) {
	t.Helper()
	dir := filepath.Join(t.TempDir(), "canvas")
	s, err := Open(dir, func(id, kind string) bool { return id == "aud" && kind == Audio || id == "img" && kind == Image })
	if err != nil {
		t.Fatal(err)
	}
	return s, dir
}

func add(t *testing.T, s *Store, typ string, c Content) Widget {
	t.Helper()
	w, err := s.Add(chat, You, typ, "Title "+typ, c, "")
	if err != nil {
		t.Fatalf("%s: %v", typ, err)
	}
	return w
}

func ptr(n int) *int { return &n }

func TestEveryWidgetType(t *testing.T) {
	s, _ := open(t)
	add(t, s, Text, Content{Text: "hello **there**"})
	add(t, s, Table, Content{Columns: []string{"A", "B"}, Rows: [][]string{{"1", "2"}, {"3"}}})
	add(t, s, Image, Content{Source: "img", Caption: "board"})
	add(t, s, Audio, Content{Source: "aud"})
	add(t, s, Transcript, Content{Source: "aud", Lines: []Line{{T: 729, Who: "Mr. Keller", Text: "Matching takes three days."}}})
	add(t, s, KeyPoints, Content{Points: []Point{{Text: "three days", T: ptr(751)}, {Text: "no time"}}})
	list, err := s.List(chat)
	if err != nil || len(list) != 6 {
		t.Fatalf("list: %v %d", err, len(list))
	}
	if got := list[1].Content.Rows[1]; len(got) != 2 || got[1] != "" {
		t.Errorf("a short row is padded: %v", got)
	}
	for _, w := range list {
		if w.By != You || w.Versions != nil || w.Rev != 1 {
			t.Errorf("widget: %+v", w)
		}
	}
}

func TestInvalidContentIsRefused(t *testing.T) {
	s, _ := open(t)
	bad := map[string]Content{
		Text:       {Text: "  "},
		Table:      {Columns: []string{}},
		Image:      {Source: "aud"}, // an audio source is not an image
		Audio:      {Source: "../../etc/passwd"},
		Transcript: {Lines: []Line{{T: -1, Text: "x"}}},
		KeyPoints:  {Points: []Point{}},
	}
	for typ, c := range bad {
		if _, err := s.Add(chat, You, typ, "x", c, ""); err == nil {
			t.Errorf("%s accepted: %+v", typ, c)
		}
	}
	if _, err := s.Add(chat, You, "video", "x", Content{}, ""); !errors.Is(err, ErrInvalid) {
		t.Errorf("unknown type: %v", err)
	}
	if _, err := s.Add(chat, "someone", Text, "x", Content{Text: "t"}, ""); !errors.Is(err, ErrInvalid) {
		t.Errorf("unknown author: %v", err)
	}
	if _, err := s.Add(chat, You, Text, " ", Content{Text: "t"}, ""); !errors.Is(err, ErrInvalid) {
		t.Errorf("no title: %v", err)
	}
	wide := make([]string, MaxCols+1)
	if _, err := s.Add(chat, You, Table, "x", Content{Columns: wide}, ""); !errors.Is(err, ErrInvalid) {
		t.Errorf("too many columns: %v", err)
	}
	if _, err := s.Add(chat, You, Table, "x", Content{Columns: []string{"a"}, Rows: [][]string{{"1", "2"}}}, ""); !errors.Is(err, ErrInvalid) {
		t.Errorf("row wider than the table: %v", err)
	}
	if list, _ := s.List(chat); len(list) != 0 {
		t.Errorf("a refused widget was stored: %v", list)
	}
	// Control characters and over-long text are cleaned, not stored.
	b, err := s.Add(chat, Model, Text, "a\x00b\nc"+strings.Repeat("x", 300), Content{Text: "t"}, "")
	if err != nil || strings.ContainsAny(b.Title, "\x00\n") || len([]rune(b.Title)) > MaxTitle {
		t.Errorf("title: %q %v", b.Title, err)
	}
}

func TestEditVersionsAndRestore(t *testing.T) {
	s, _ := open(t)
	b := add(t, s, Text, Content{Text: "one"})
	title := "Renamed"
	b2, err := s.Edit(chat, b.ID, You, &title, &Content{Text: "two"}, b.Rev)
	if err != nil || b2.Rev != 2 || b2.Title != "Renamed" || b2.Content.Text != "two" {
		t.Fatalf("edit: %+v %v", b2, err)
	}
	if _, err := s.Edit(chat, b.ID, You, nil, &Content{Text: "stale"}, b.Rev); !errors.Is(err, ErrConflict) {
		t.Errorf("stale edit: %v", err)
	}
	if _, err := s.Edit(chat, b.ID, Model, nil, &Content{Text: "three"}, 0); err != nil {
		t.Fatal(err)
	}
	vs, _ := s.Versions(chat, b.ID)
	if len(vs) != 3 || vs[0].Content.Text != "three" || vs[2].Content.Text != "one" || vs[0].By != Model || vs[2].Note != "created" {
		t.Fatalf("versions: %+v", vs)
	}
	checkRestore(t, s, b, vs)
}

func checkRestore(t *testing.T, s *Store, w Widget, vs []Version) {
	t.Helper()
	back, err := s.Restore(chat, w.ID, You, vs[2].ID)
	if err != nil || back.Content.Text != "one" || back.Rev != 4 {
		t.Fatalf("restore: %+v %v", back, err)
	}
	if vs, _ := s.Versions(chat, w.ID); len(vs) != 4 || vs[0].Note != "restored" {
		t.Errorf("a restore is a version: %+v", vs)
	}
	if _, err := s.Restore(chat, w.ID, You, "nope"); !errors.Is(err, ErrNotFound) {
		t.Errorf("unknown version: %v", err)
	}
}

func TestVersionsAreCapped(t *testing.T) {
	s, _ := open(t)
	b := add(t, s, Text, Content{Text: "one"})
	for i := 0; i < MaxVersions+5; i++ {
		_, _ = s.Edit(chat, b.ID, You, nil, &Content{Text: "x"}, 0)
	}
	if vs, _ := s.Versions(chat, b.ID); len(vs) != MaxVersions {
		t.Errorf("versions are capped: %d", len(vs))
	}
}

func TestMoveDeleteAndBringBack(t *testing.T) {
	s, _ := open(t)
	a := add(t, s, Text, Content{Text: "a"})
	b := add(t, s, Text, Content{Text: "b"})
	c := add(t, s, Text, Content{Text: "c"})
	order := func() string {
		list, _ := s.List(chat)
		var out []string
		for _, x := range list {
			out = append(out, x.Content.Text)
		}
		return strings.Join(out, "")
	}
	if err := s.Move(chat, c.ID, 0); err != nil || order() != "cab" {
		t.Errorf("to the top: %s %v", order(), err)
	}
	if err := s.Move(chat, c.ID, 99); err != nil || order() != "abc" {
		t.Errorf("to the end: %s %v", order(), err)
	}
	checkDelete(t, s, order, a, b, c)
}

func checkDelete(t *testing.T, s *Store, order func() string, a, b, c Widget) {
	t.Helper()
	if err := s.Delete(chat, b.ID, Model); err != nil || order() != "ac" {
		t.Errorf("delete: %s %v", order(), err)
	}
	if err := s.Move(chat, a.ID, 1); err != nil || order() != "ca" {
		t.Errorf("move around a deleted widget: %s %v", order(), err)
	}
	if gone, _ := s.Deleted(chat); len(gone) != 1 || gone[0].ID != b.ID {
		t.Errorf("deleted: %+v", gone)
	}
	if _, err := s.Edit(chat, b.ID, You, nil, &Content{Text: "x"}, 0); !errors.Is(err, ErrNotFound) {
		t.Errorf("edit of a deleted widget: %v", err)
	}
	if back, err := s.Undelete(chat, b.ID, You); err != nil || back.Content.Text != "b" || order() != "bca" {
		t.Errorf("bring back: %s %v", order(), err)
	}
	if vs, _ := s.Versions(chat, b.ID); len(vs) != 3 || vs[1].Note != "deleted" {
		t.Errorf("delete and return are versions: %+v", vs)
	}
}

func TestAddAfterAndLimit(t *testing.T) {
	s, _ := open(t)
	a := add(t, s, Text, Content{Text: "a"})
	add(t, s, Text, Content{Text: "c"})
	if _, err := s.Add(chat, You, Text, "b", Content{Text: "b"}, a.ID); err != nil {
		t.Fatal(err)
	}
	list, _ := s.List(chat)
	if list[1].Content.Text != "b" {
		t.Errorf("after: %+v", list)
	}
	if _, err := s.Add(chat, You, Text, "b", Content{Text: "b"}, "zzzz"); !errors.Is(err, ErrNotFound) {
		t.Errorf("after an unknown widget: %v", err)
	}
	for i := 0; i < MaxWidgets-3; i++ {
		add(t, s, Text, Content{Text: "x"})
	}
	if _, err := s.Add(chat, You, Text, "x", Content{Text: "x"}, ""); !errors.Is(err, ErrFull) {
		t.Errorf("one too many: %v", err)
	}
}

func TestIDsAndFiles(t *testing.T) {
	s, dir := open(t)
	for _, c := range []string{"", "..", "../x", "a/b", "ABCDEF0123456789ABCDEF0123456789"} {
		if _, err := s.List(c); !errors.Is(err, ErrNotFound) {
			t.Errorf("List(%q): %v", c, err)
		}
		if _, err := s.Add(c, You, Text, "x", Content{Text: "t"}, ""); !errors.Is(err, ErrNotFound) {
			t.Errorf("Add(%q): %v", c, err)
		}
	}
	b := add(t, s, Text, Content{Text: "secret-marker"})
	for _, id := range []string{"", "..", "x/y", strings.Repeat("g", 16)} {
		if err := s.Delete(chat, id, You); !errors.Is(err, ErrNotFound) {
			t.Errorf("Delete(%q): %v", id, err)
		}
	}
	info, err := os.Stat(filepath.Join(dir, chat+".json"))
	if err != nil || (runtime.GOOS != "windows" && info.Mode().Perm() != 0o600) {
		t.Errorf("file: %v %v", info, err)
	}
	if entries, _ := os.ReadDir(dir); len(entries) != 1 {
		t.Errorf("stray files: %v", entries)
	}
	if err := s.DeleteChat(chat); err != nil {
		t.Fatal(err)
	}
	if entries, _ := os.ReadDir(dir); len(entries) != 0 {
		t.Errorf("a deleted chat left its canvas: %v", entries)
	}
	if list, _ := s.List(chat); len(list) != 0 {
		t.Errorf("after delete: %v %s", list, b.ID)
	}
	if err := s.DeleteChat(chat); err != nil {
		t.Errorf("second delete: %v", err)
	}
}

func TestDamagedFileIsNotReplaced(t *testing.T) {
	s, dir := open(t)
	_ = os.WriteFile(filepath.Join(dir, chat+".json"), []byte("{broken"), 0o600)
	if _, err := s.List(chat); err == nil {
		t.Error("a damaged file was read as empty")
	}
	if _, err := s.Add(chat, You, Text, "x", Content{Text: "t"}, ""); err == nil {
		t.Error("a damaged file was overwritten")
	}
	if b, _ := os.ReadFile(filepath.Join(dir, chat+".json")); string(b) != "{broken" {
		t.Error("the damaged file changed")
	}
}

func TestUsedIsToldAboutSources(t *testing.T) {
	s, _ := open(t)
	var got []string
	s.Used = func(c, src string) { got = append(got, c+":"+src) }
	add(t, s, Audio, Content{Source: "aud"})
	b := add(t, s, Image, Content{Source: "img"})
	if _, err := s.Edit(chat, b.ID, You, nil, &Content{Source: "img", Caption: "x"}, 0); err != nil {
		t.Fatal(err)
	}
	add(t, s, Text, Content{Text: "no source"})
	if len(got) != 3 || got[0] != chat+":aud" {
		t.Errorf("used: %v", got)
	}
}

func TestLegacyBlocksFileLoadsAndRewritesToWidgets(t *testing.T) {
	s, dir := open(t)
	legacy := `{"blocks":[{"id":"0123456789abcdef","type":"text","title":"Legacy note","by":"you","content":{"text":"hello"},"rev":1,"created":"2026-12-08T10:00:00Z","updated":"2026-12-08T10:00:00Z"}]}`
	path := filepath.Join(dir, chat+".json")
	if err := os.WriteFile(path, []byte(legacy), 0o600); err != nil {
		t.Fatal(err)
	}
	list, err := s.List(chat)
	if err != nil || len(list) != 1 || list[0].ID != "0123456789abcdef" || list[0].Title != "Legacy note" || list[0].Content.Text != "hello" {
		t.Fatalf("legacy load: %+v (err=%v)", list, err)
	}
	if _, err := s.Edit(chat, list[0].ID, You, nil, &Content{Text: "updated"}, list[0].Rev); err != nil {
		t.Fatalf("edit legacy widget: %v", err)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(raw), `"widgets":[`) || strings.Contains(string(raw), `"blocks":`) {
		t.Errorf("expected rewritten file to use widgets key only, got: %s", string(raw))
	}
	reloaded, err := s.List(chat)
	if err != nil || len(reloaded) != 1 || reloaded[0].Content.Text != "updated" {
		t.Fatalf("reloaded widgets: %+v (err=%v)", reloaded, err)
	}
}

// A paired device sees the list without local widgets; its index must count only those.
func TestMoveAmongVisibleIgnoresHiddenWidgets(t *testing.T) {
	s, _ := open(t)
	a := add(t, s, Text, Content{Text: "a"})
	h := add(t, s, Text, Content{Text: "h"}) // hidden from the caller
	add(t, s, Text, Content{Text: "b"})
	c := add(t, s, Text, Content{Text: "c"})
	visible := func(w Widget) bool { return w.ID != h.ID }
	order := func() string {
		list, _ := s.List(chat)
		var out []string
		for _, x := range list {
			out = append(out, x.Content.Text)
		}
		return strings.Join(out, "")
	}
	// The phone sees a, b, c; "Down" on a sends index 1 and means "after b".
	if err := s.MoveAmong(chat, a.ID, 1, visible); err != nil || order() != "hbac" {
		t.Fatalf("down among visible: %s %v", order(), err)
	}
	// "Up" on c sends index 1 (between b and a), which must not land before the hidden widget.
	if err := s.MoveAmong(chat, c.ID, 1, visible); err != nil || order() != "hbca" {
		t.Fatalf("up among visible: %s %v", order(), err)
	}
	if err := s.MoveAmong(chat, c.ID, 99, visible); err != nil || order() != "hbac" {
		t.Fatalf("to the end among visible: %s %v", order(), err)
	}
}
