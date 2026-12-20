// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package notes

import (
	"errors"
	"strings"
	"testing"
)

func TestTaskUndoAcrossPages(t *testing.T) {
	s, dir := open(t)
	must(s.Create("", "A", "a"))
	must(s.Create("", "B", "[a](A.md)"))
	act := Actor{By: "model", Task: "t1", Label: "Sort pages"}
	must(s.CreateAs(act, "", "Overview", "x"))
	must(s.SaveAs(act, "A", "a2", must(s.Page("A")).Rev))
	must(s.MoveAs(act, "A", "Overview"))
	must(s.RenameAs(act, "Overview/A", "A1"))
	if ed := must(s.Page("Overview/A1")).Edit; ed == nil || ed.Task != "t1" || ed.Label != "Sort pages" {
		t.Errorf("edit mark: %+v", ed)
	}
	if must(s.Page("B")).Edit != nil {
		t.Error("B was rewritten by the rename; it carries no mark of its own")
	}
	if n, err := s.UndoTask("t1"); err != nil || n != 4 {
		t.Fatalf("undo task: %d %v", n, err)
	}
	if got := treeOf(t, s); got != "A,B" {
		t.Errorf("tree after the undo: %s", got)
	}
	if read(t, dir, "A.md") != "a" || read(t, dir, "B.md") != "[a](A.md)" {
		t.Errorf("texts: %q %q", read(t, dir, "A.md"), read(t, dir, "B.md"))
	}
	if _, err := s.UndoTask("t1"); !errors.Is(err, ErrNotFound) {
		t.Errorf("second undo: %v", err)
	}
}

func TestTaskUndoRefusedAfterLaterWork(t *testing.T) {
	s, _ := open(t)
	act := Actor{By: "model", Task: "t1", Label: "x"}
	must(s.CreateAs(act, "", "A", "a"))
	must(s.Create("", "B", "b")) // the user works after the task
	if _, err := s.UndoTask("t1"); !errors.Is(err, ErrConflict) {
		t.Errorf("undo under later work: %v", err)
	}
	if _, err := s.UndoTask(""); !errors.Is(err, ErrInvalid) {
		t.Errorf("empty task: %v", err)
	}
	if treeOf(t, s) != "A,B" {
		t.Error("a refused undo changed the pages")
	}
	if s.TaskEntries("t1") != 1 {
		t.Error("task entries")
	}
}

func TestSearch(t *testing.T) {
	s, _ := open(t)
	must(s.Create("", "Keller", "Mid-size wholesaler. Bank matching takes three days."))
	must(s.Create("", "Notes", "nothing here"))
	must(s.Create("", "Bank", ""))
	hits := must(s.Search("BANK matching", 10))
	if len(hits) != 1 || hits[0].Path != "Keller" || !strings.Contains(hits[0].Snippet, "Bank matching") {
		t.Errorf("hits: %+v", hits)
	}
	if hits := must(s.Search("bank", 10)); len(hits) != 2 {
		t.Errorf("name and text hits: %+v", hits)
	}
	if hits := must(s.Search("bank", 1)); len(hits) != 1 {
		t.Errorf("limit: %+v", hits)
	}
	for _, q := range []string{"", "   ", strings.Repeat("x", MaxNameRunes+1)} {
		if _, err := s.Search(q, 5); !errors.Is(err, ErrInvalid) {
			t.Errorf("query %q: %v", q, err)
		}
	}
}

func TestSearchSnippetIsPlainText(t *testing.T) {
	s, _ := open(t)
	must(s.Create("", "Plan", "# Plan\n\nSee **bank matching** in [the guide](https://example.com/x) and `run.sh`."))
	hits := must(s.Search("matching", 10))
	if len(hits) != 1 {
		t.Fatalf("hits: %+v", hits)
	}
	for _, mark := range []string{"**", "](", "`", "# "} {
		if strings.Contains(hits[0].Snippet, mark) {
			t.Errorf("snippet %q holds %q", hits[0].Snippet, mark)
		}
	}
	if !strings.Contains(hits[0].Snippet, "bank matching in the guide") {
		t.Errorf("snippet %q lost words", hits[0].Snippet)
	}
}
