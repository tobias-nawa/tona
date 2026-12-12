// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package notes

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"testing"
)

func TestJournalRejectsInvalidTrashID(t *testing.T) {
	dir := t.TempDir()
	s, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := s.Create("", "Keep", "important"); err != nil {
		t.Fatal(err)
	}
	_ = s.Close()

	// Tamper with journal.json so Trash escapes .tona-history/trash/.
	bad := []Entry{{ID: "0123456789abcdef", Op: "delete", Path: "Gone", Trash: "../../Keep.md"}}
	raw, err := json.Marshal(bad)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, journalFile), raw, 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := Open(dir); err == nil {
		t.Fatal("Open accepted invalid trash id in journal.json")
	}
	if data, err := os.ReadFile(filepath.Join(dir, "Keep.md")); err != nil || string(data) != "important" {
		t.Fatalf("sibling file affected: %q, %v", data, err)
	}
}

func TestAddAndRestoreRejectInvalidTrashID(t *testing.T) {
	s, dir := open(t)
	must(s.Create("", "Keep", "important"))

	if err := s.add(Entry{ID: "0123456789abcdef", Op: "delete", Path: "X", Trash: "../../Keep.md"}); !errors.Is(err, ErrInvalid) {
		t.Fatalf("add with bad trash id: got %v, want ErrInvalid", err)
	}

	// Even if a tampered entry is already in memory, restore and eviction refuse to delete sibling files.
	s.mu.Lock()
	s.journal = append(s.journal, Entry{ID: "fedcba9876543210", Op: "delete", Path: "Gone", Trash: "../../Keep.md"})
	idx := len(s.journal) - 1
	err := s.restore(idx)
	s.mu.Unlock()
	if !errors.Is(err, ErrConflict) {
		t.Fatalf("restore with bad trash id: got %v, want ErrConflict", err)
	}
	if read(t, dir, "Keep.md") != "important" {
		t.Fatal("restore removed or modified sibling file")
	}
}

func TestJournalAddRollsBackOnPersistFailure(t *testing.T) {
	s, dir := open(t)
	must(s.Create("", "A", "hello"))
	beforeLen := len(s.Journal())

	// Replace journal.json with a non-empty directory so atomic rename fails deterministically on any OS/user.
	jpath := filepath.Join(dir, journalFile)
	if err := os.Remove(jpath); err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(jpath, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(jpath, "blocker"), []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}

	s.mu.Lock()
	err := s.add(Entry{ID: "0123456789abcdef", Op: "create", Path: "B"})
	s.mu.Unlock()
	if err == nil {
		t.Fatal("expected add to fail when journal.json cannot be replaced")
	}
	if got := len(s.Journal()); got != beforeLen {
		t.Fatalf("in-memory journal mutated on save failure: got %d entries, want %d", got, beforeLen)
	}
}

func TestGenAdvancesOnCrossProcessWriteAndScopeChange(t *testing.T) {
	dir := t.TempDir()
	appStore, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer appStore.Close()
	agentStore, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer agentStore.Close()

	gen0 := appStore.Gen()
	actor := Actor{By: "model", Task: "bg-task", Label: "Agent note"}
	if _, err := agentStore.CreateAs(actor, "", "Inbox", "# Inbox\n\n- [ ] Follow up with vendor\n"); err != nil {
		t.Fatal(err)
	}
	gen1 := appStore.Gen()
	if gen1 <= gen0 {
		t.Fatalf("appStore.Gen() did not advance after cross-process CreateAs: before=%d after=%d", gen0, gen1)
	}
	if genAgain := appStore.Gen(); genAgain != gen1 {
		t.Fatalf("appStore.Gen() changed without further writes: got %d, want %d", genAgain, gen1)
	}

	if _, err := agentStore.SetScope("Inbox", ScopeLocal); err != nil {
		t.Fatal(err)
	}
	gen2 := appStore.Gen()
	if gen2 <= gen1 {
		t.Fatalf("appStore.Gen() did not advance after cross-process SetScope: before=%d after=%d", gen1, gen2)
	}
}
