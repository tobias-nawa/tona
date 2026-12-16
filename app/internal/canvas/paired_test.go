// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package canvas

import (
	"errors"
	"testing"
	"time"
)

func TestPairedStoreHidesAndProtectsLocalWidgets(t *testing.T) {
	s, err := Open(t.TempDir(), nil)
	if err != nil {
		t.Fatal(err)
	}
	chat := "0123456789abcdef0123456789abcdef"
	calc, _, err := s.RecordCalcScoped(chat, Model, "6*7", "", true)
	if err != nil {
		t.Fatal(err)
	}
	txt, err := s.Add(chat, Model, Text, "Secret", Content{Text: "secret", Local: true}, "")
	if err != nil {
		t.Fatal(err)
	}
	pub, err := s.Add(chat, Model, Text, "Shared", Content{Text: "shared"}, "")
	if err != nil {
		t.Fatal(err)
	}
	p := s.Paired()
	checkPairedReads(t, p, chat, txt, pub)
	checkPairedWrites(t, p, chat, calc, txt, pub)
	checkLocalUntouched(t, s, chat, calc, txt)
}

func checkPairedReads(t *testing.T, p PairedStore, chat string, txt, pub Widget) {
	t.Helper()
	list, err := p.List(chat)
	if err != nil || len(list) != 1 || list[0].ID != pub.ID {
		t.Fatalf("paired List = %+v err=%v, want only the shared widget", list, err)
	}
	if _, err := p.Get(chat, txt.ID); !errors.Is(err, ErrNotFound) {
		t.Fatalf("paired Get local = %v, want ErrNotFound", err)
	}
}

func checkPairedWrites(t *testing.T, p PairedStore, chat string, calc, txt, pub Widget) {
	t.Helper()
	title := "Hacked"
	if _, err := p.Edit(chat, txt.ID, Model, &title, nil, 0); !errors.Is(err, ErrNotFound) {
		t.Fatalf("paired Edit local = %v, want ErrNotFound", err)
	}
	if err := p.Delete(chat, calc.ID, Model); !errors.Is(err, ErrNotFound) {
		t.Fatalf("paired Delete local = %v, want ErrNotFound", err)
	}
	if _, err := p.LastCalcAnswer(chat); !errors.Is(err, ErrNotFound) {
		t.Fatalf("paired LastCalcAnswer = %v, want ErrNotFound", err)
	}
	for _, expr := range []string{"ans+1", ""} {
		if _, _, err := p.RecordCalcScoped(chat, Model, expr, "", false); !errors.Is(err, ErrNotFound) {
			t.Fatalf("paired RecordCalc %q on local calculator = %v, want ErrNotFound", expr, err)
		}
	}
	if _, _, err := p.FireClock(chat, txt.ID, time.Now()); !errors.Is(err, ErrNotFound) {
		t.Fatalf("paired FireClock local = %v, want ErrNotFound", err)
	}
	if _, err := p.Edit(chat, pub.ID, Model, &title, nil, 0); err != nil {
		t.Fatalf("paired Edit shared: %v", err)
	}
	if _, err := p.Add(chat, Model, Text, "New", Content{Text: "n"}, ""); err != nil {
		t.Fatalf("paired Add: %v", err)
	}
	if err := p.Delete(chat, pub.ID, Model); err != nil {
		t.Fatalf("paired Delete shared: %v", err)
	}

}

func checkLocalUntouched(t *testing.T, s *Store, chat string, calc, txt Widget) {
	t.Helper()
	cur, err := s.Get(chat, calc.ID)
	if err != nil || cur.Rev != calc.Rev || cur.Content.Result != "42" {
		t.Fatalf("local calculator changed: %+v err=%v", cur, err)
	}
	cur, err = s.Get(chat, txt.ID)
	if err != nil || cur.Rev != txt.Rev || cur.Title != "Secret" {
		t.Fatalf("local text widget changed: %+v err=%v", cur, err)
	}
}

func TestPairedStoreCalcUsesSharedCalculator(t *testing.T) {
	s, err := Open(t.TempDir(), nil)
	if err != nil {
		t.Fatal(err)
	}
	chat := "0123456789abcdef0123456789abcdef"
	p := s.Paired()
	if _, _, err := p.RecordCalcScoped(chat, Model, "2*3", "", false); err != nil {
		t.Fatal(err)
	}
	prev, err := p.LastCalcAnswer(chat)
	if err != nil || prev == nil || *prev != 6 {
		t.Fatalf("LastCalcAnswer = %v err=%v, want 6", prev, err)
	}
}

// TestPairedAllowingChecksUnderLock flips the rule between the handler's earlier check and the write: the write
// must see the new rule, because it runs under the store lock.
func TestPairedAllowingChecksUnderLock(t *testing.T) {
	s, err := Open(t.TempDir(), nil)
	if err != nil {
		t.Fatal(err)
	}
	chat := "0123456789abcdef0123456789abcdef"
	w, err := s.Add(chat, Model, Text, "Note", Content{Text: "ok"}, "")
	if err != nil {
		t.Fatal(err)
	}
	other, err := s.Add(chat, Model, Text, "Other", Content{Text: "ok"}, "")
	if err != nil {
		t.Fatal(err)
	}
	restricted := false
	p := s.PairedAllowing(func(c Content) bool { return !restricted && c.Text != "blocked" })
	if _, err := p.Edit(chat, w.ID, You, nil, &Content{Text: "blocked"}, 0); !errors.Is(err, ErrRestricted) {
		t.Fatalf("edit to restricted content = %v, want ErrRestricted", err)
	}
	restricted = true // the scope changed after the handler looked
	title := "x"
	if _, err := p.Edit(chat, w.ID, You, &title, nil, 0); !errors.Is(err, ErrNotFound) {
		t.Fatalf("edit of a widget that became restricted = %v, want ErrNotFound", err)
	}
	if err := p.Delete(chat, w.ID, You); !errors.Is(err, ErrNotFound) {
		t.Fatalf("delete = %v, want ErrNotFound", err)
	}
	if err := p.MoveAmong(chat, w.ID, 0); !errors.Is(err, ErrNotFound) {
		t.Fatalf("move = %v, want ErrNotFound", err)
	}
	if _, err := p.Restore(chat, w.ID, You, "none"); !errors.Is(err, ErrNotFound) {
		t.Fatalf("restore = %v, want ErrNotFound", err)
	}
	restricted = false
	if err := p.Delete(chat, other.ID, You); err != nil {
		t.Fatal(err)
	}
	restricted = true
	if _, err := p.Undelete(chat, other.ID, You); !errors.Is(err, ErrNotFound) {
		t.Fatalf("undelete = %v, want ErrNotFound", err)
	}
	got, err := s.Get(chat, w.ID)
	if err != nil || got.Title != "Note" || got.Rev != w.Rev {
		t.Fatalf("restricted widget changed: %+v %v", got, err)
	}
}
