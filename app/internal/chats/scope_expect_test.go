// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package chats

import (
	"errors"
	"testing"
	"time"
)

func seedTwoTurns(t *testing.T) (*Store, Chat) {
	t.Helper()
	s, _ := open(t)
	c, err := s.Create("")
	if err != nil {
		t.Fatal(err)
	}
	base := time.Date(2026, 12, 1, 9, 0, 0, 123456789, time.UTC)
	c, err = s.Append(c.ID,
		Message{Role: "user", Content: "private question", Time: base},
		Message{Role: "assistant", Content: "answer", Time: base.Add(time.Second)},
	)
	if err != nil {
		t.Fatal(err)
	}
	return s, c
}

func TestSetMessageScopeIfRejectsShiftedIndex(t *testing.T) {
	s, c := seedTwoTurns(t)
	want := &Identity{Role: "user", Time: c.Messages[0].Time}
	// A compaction summary lands at index 1 and pushes the assistant message to index 2.
	if _, err := s.InsertCompact(c.ID, 1, "summary", 1); err != nil {
		t.Fatal(err)
	}
	if _, err := s.SetMessageScopeIf(c.ID, 1, ScopeLocal, want); !errors.Is(err, ErrMessageChanged) {
		t.Fatalf("stale index: err = %v, want ErrMessageChanged", err)
	}
	got, _ := s.Get(c.ID)
	for i, m := range got.Messages {
		if m.Scope != "" {
			t.Fatalf("message %d changed scope to %q despite the mismatch", i, m.Scope)
		}
	}
	assistant := &Identity{Role: "assistant", Time: c.Messages[1].Time}
	if _, err := s.SetMessageScopeIf(c.ID, 2, ScopeLocal, assistant); err != nil {
		t.Fatalf("matching identity at the shifted index: %v", err)
	}
}

func TestSetMessageScopeIfMatchingAndNil(t *testing.T) {
	s, c := seedTwoTurns(t)
	ok := &Identity{Role: "user", Time: c.Messages[0].Time.In(time.FixedZone("x", 3600))}
	if m, err := s.SetMessageScopeIf(c.ID, 0, ScopeLocal, ok); err != nil || m.Scope != ScopeLocal {
		t.Fatalf("matching expect: %v %q", err, m.Scope)
	}
	if _, err := s.SetMessageScopeIf(c.ID, 0, ScopeShared, &Identity{Role: "assistant", Time: c.Messages[0].Time}); !errors.Is(err, ErrMessageChanged) {
		t.Fatalf("wrong role: %v", err)
	}
	if _, err := s.SetMessageScope(c.ID, 0, ScopeShared); err != nil {
		t.Fatalf("without expect the index decides: %v", err)
	}
}

func TestSetAttachmentScopeIfRejectsMismatch(t *testing.T) {
	s, _ := open(t)
	c, _ := s.Create("")
	tm := time.Date(2026, 12, 1, 9, 0, 0, 5, time.UTC)
	c, err := s.Append(c.ID, Message{Role: "user", Content: "x", Time: tm, Attachments: []Attachment{{Name: "a.txt", Kind: "text", Mime: "text/plain"}}})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := s.SetAttachmentScopeIf(c.ID, 0, 0, ScopeLocal, &Identity{Role: "user", Time: tm.Add(time.Nanosecond)}); !errors.Is(err, ErrMessageChanged) {
		t.Fatalf("err = %v", err)
	}
	if att, err := s.SetAttachmentScopeIf(c.ID, 0, 0, ScopeLocal, &Identity{Role: "user", Time: tm}); err != nil || att.Scope != ScopeLocal {
		t.Fatalf("match: %v %q", err, att.Scope)
	}
}
