// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"context"
	"sync"
	"testing"
	"time"
)

type statefulDeadlineSink struct {
	mu      sync.Mutex
	active  map[string]time.Time
	synced  []string
	removed []string
}

func newStatefulDeadlineSink() *statefulDeadlineSink {
	return &statefulDeadlineSink{active: map[string]time.Time{}}
}

func (s *statefulDeadlineSink) SyncDocumentDeadline(docID, _, _ string, due time.Time) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.active[docID] = due
	s.synced = append(s.synced, docID+":"+due.Format("2006-01-02"))
	return nil
}

func (s *statefulDeadlineSink) RemoveDocumentDeadline(docID string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	delete(s.active, docID)
	s.removed = append(s.removed, docID)
	return nil
}

func (s *statefulDeadlineSink) dueDate(docID string) (string, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	due, ok := s.active[docID]
	if !ok {
		return "", false
	}
	return due.Format("2006-01-02"), true
}

func (s *statefulDeadlineSink) removeCount(docID string) int {
	s.mu.Lock()
	defer s.mu.Unlock()
	n := 0
	for _, id := range s.removed {
		if id == docID {
			n++
		}
	}
	return n
}

func (s *statefulDeadlineSink) syncCount() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.synced)
}

func assertActiveDeadline(t *testing.T, sink *statefulDeadlineSink, docID, want string) {
	t.Helper()
	got, ok := sink.dueDate(docID)
	if !ok || got != want {
		t.Fatalf("active deadline for %s = (%q, %v); want (%q, true)", docID, got, ok, want)
	}
}

func assertNoActiveDeadline(t *testing.T, sink *statefulDeadlineSink, docID string) {
	t.Helper()
	if got, ok := sink.dueDate(docID); ok {
		t.Fatalf("expected no active deadline for %s, got %q", docID, got)
	}
}

func TestUpdateFieldsClearAndInvalidDeadlineRemovesReminder(t *testing.T) {
	st := mustOpen(t)
	sink := newStatefulDeadlineSink()
	st.DeadlinesSink = sink

	doc, err := st.Ingest(context.Background(), "inv.txt", []byte("Invoice\nFrom: PowerCo\nDate: 2027-01-01\nDue by: 2027-01-15\nTotal: 90.00 EUR\n"), nil)
	if err != nil {
		t.Fatal(err)
	}
	assertActiveDeadline(t, sink, doc.ID, "2027-01-15")

	// Clearing deadline removes the scheduled reminder.
	empty := ""
	if _, err := st.UpdateFields(doc.ID, FieldPatch{Deadline: &empty}, "user"); err != nil {
		t.Fatal(err)
	}
	assertNoActiveDeadline(t, sink, doc.ID)
	if sink.removeCount(doc.ID) == 0 {
		t.Fatalf("expected RemoveDocumentDeadline(%s) after clearing deadline", doc.ID)
	}

	// Setting a new valid deadline re-registers the reminder.
	next := "2027-02-20"
	if _, err := st.UpdateFields(doc.ID, FieldPatch{Deadline: &next}, "user"); err != nil {
		t.Fatal(err)
	}
	assertActiveDeadline(t, sink, doc.ID, "2027-02-20")

	// Setting an unparseable deadline removes the prior reminder.
	prevRemovals := sink.removeCount(doc.ID)
	invalid := "not-a-date"
	if _, err := st.UpdateFields(doc.ID, FieldPatch{Deadline: &invalid}, "user"); err != nil {
		t.Fatal(err)
	}
	assertNoActiveDeadline(t, sink, doc.ID)
	if sink.removeCount(doc.ID) <= prevRemovals {
		t.Fatalf("expected RemoveDocumentDeadline(%s) on invalid deadline", doc.ID)
	}

	// Setting a whitespace-only deadline also removes a prior reminder.
	validAgain := "2027-03-05"
	if _, err := st.UpdateFields(doc.ID, FieldPatch{Deadline: &validAgain}, "user"); err != nil {
		t.Fatal(err)
	}
	assertActiveDeadline(t, sink, doc.ID, "2027-03-05")
	spaces := "   "
	if _, err := st.UpdateFields(doc.ID, FieldPatch{Deadline: &spaces}, "user"); err != nil {
		t.Fatal(err)
	}
	assertNoActiveDeadline(t, sink, doc.ID)
}

func TestLocalScopeRemovesAndBlocksDeadlineReminder(t *testing.T) {
	st := mustOpen(t)
	sink := newStatefulDeadlineSink()
	st.DeadlinesSink = sink

	doc, err := st.Ingest(context.Background(), "priv.txt", []byte("Invoice\nFrom: SecretCo\nDate: 2027-03-01\nDue by: 2027-03-10\nTotal: 50.00 EUR\n"), nil)
	if err != nil {
		t.Fatal(err)
	}
	assertActiveDeadline(t, sink, doc.ID, "2027-03-10")

	localDoc, err := st.SetScope(doc.ID, ScopeLocal, "chat-1")
	if err != nil {
		t.Fatal(err)
	}
	assertNoActiveDeadline(t, sink, doc.ID)
	if sink.removeCount(doc.ID) == 0 {
		t.Fatalf("expected RemoveDocumentDeadline(%s) when moving to local scope", doc.ID)
	}

	// Editing a local document with a valid deadline must never register a shared reminder.
	syncsBefore := sink.syncCount()
	updatedDL := "2027-04-01"
	localDoc, err = st.UpdateFields(localDoc.ID, FieldPatch{Deadline: &updatedDL}, "user")
	if err != nil {
		t.Fatal(err)
	}
	assertNoActiveDeadline(t, sink, doc.ID)
	if sink.syncCount() != syncsBefore {
		t.Fatalf("local document edit registered shared reminder: synced=%v", sink.synced)
	}

	// Directly syncing a local doc purges any stale reminder and never registers one.
	sink.mu.Lock()
	sink.active[localDoc.ID] = time.Date(2027, 4, 1, 9, 0, 0, 0, time.UTC)
	sink.mu.Unlock()
	st.syncDeadlineReminder(localDoc)
	assertNoActiveDeadline(t, sink, localDoc.ID)
	if sink.syncCount() != syncsBefore {
		t.Fatalf("syncDeadlineReminder registered reminder for local doc: synced=%v", sink.synced)
	}

	// Returning the document to shared scope re-registers its deadline reminder.
	if _, err := st.SetScope(doc.ID, ScopeShared, ""); err != nil {
		t.Fatal(err)
	}
	assertActiveDeadline(t, sink, doc.ID, "2027-04-01")
}

func TestUndoRestoresAndRemovesDeadlineReminder(t *testing.T) {
	st := mustOpen(t)
	sink := newStatefulDeadlineSink()
	st.DeadlinesSink = sink
	ctx := context.Background()

	// 1) Undo after clearing a deadline restores the prior reminder.
	docA, err := st.Ingest(ctx, "a.txt", []byte("Invoice\nFrom: AlphaCo\nDate: 2027-04-01\nDue by: 2027-05-01\nTotal: 40.00 EUR\n"), nil)
	if err != nil {
		t.Fatal(err)
	}
	assertActiveDeadline(t, sink, docA.ID, "2027-05-01")
	empty := ""
	if _, err := st.UpdateFields(docA.ID, FieldPatch{Deadline: &empty}, "user"); err != nil {
		t.Fatal(err)
	}
	assertNoActiveDeadline(t, sink, docA.ID)
	if _, err := st.Undo(docA.ID); err != nil {
		t.Fatal(err)
	}
	assertActiveDeadline(t, sink, docA.ID, "2027-05-01")

	// 2) Undo after adding a deadline removes the reminder.
	docB, err := st.Ingest(ctx, "b.txt", []byte("Letter\nFrom: BetaCo\nDate: 2027-04-01\nNo due date here.\n"), nil)
	if err != nil {
		t.Fatal(err)
	}
	assertNoActiveDeadline(t, sink, docB.ID)
	added := "2027-06-01"
	if _, err := st.UpdateFields(docB.ID, FieldPatch{Deadline: &added}, "user"); err != nil {
		t.Fatal(err)
	}
	assertActiveDeadline(t, sink, docB.ID, "2027-06-01")
	if _, err := st.Undo(docB.ID); err != nil {
		t.Fatal(err)
	}
	assertNoActiveDeadline(t, sink, docB.ID)

	// 3) Undo after changing a deadline restores the previous due date.
	changed := "2027-08-01"
	if _, err := st.UpdateFields(docA.ID, FieldPatch{Deadline: &changed}, "user"); err != nil {
		t.Fatal(err)
	}
	assertActiveDeadline(t, sink, docA.ID, "2027-08-01")
	if _, err := st.Undo(docA.ID); err != nil {
		t.Fatal(err)
	}
	assertActiveDeadline(t, sink, docA.ID, "2027-05-01")

	// 4) Undo on a local document never registers a reminder even when the previous snapshot had a deadline.
	if _, err := st.SetScope(docA.ID, ScopeLocal, "chat-secret"); err != nil {
		t.Fatal(err)
	}
	assertNoActiveDeadline(t, sink, docA.ID)
	newTitle := "Local Edit"
	if _, err := st.UpdateFields(docA.ID, FieldPatch{Title: &newTitle}, "user"); err != nil {
		t.Fatal(err)
	}
	syncsBefore := sink.syncCount()
	if _, err := st.Undo(docA.ID); err != nil {
		t.Fatal(err)
	}
	assertNoActiveDeadline(t, sink, docA.ID)
	if sink.syncCount() != syncsBefore {
		t.Fatalf("local Undo registered shared reminder: synced=%v", sink.synced)
	}
}

func TestVersionReplaceRestoreAndSplitSyncDeadlineReminder(t *testing.T) {
	st := mustOpen(t)
	sink := newStatefulDeadlineSink()
	st.DeadlinesSink = sink
	ctx := context.Background()

	v1 := []byte("Invoice\nFrom: GammaCo\nDate: 2027-09-01\nDue by: 2027-10-01\nTotal: 120.00 EUR\n")
	v2NoDL := []byte("Invoice Paid Receipt\nFrom: GammaCo\nDate: 2027-09-05\nTotal: 120.00 EUR\nPaid in full.\n")
	v4NewDL := []byte("Invoice Revised\nFrom: GammaCo\nDate: 2027-09-10\nDue by: 2027-11-15\nTotal: 130.00 EUR\n")

	doc, err := st.Ingest(ctx, "gamma.txt", v1, nil)
	if err != nil {
		t.Fatal(err)
	}
	assertActiveDeadline(t, sink, doc.ID, "2027-10-01")

	// Replacing with a version that has no deadline removes the reminder.
	if _, err := st.AddFileVersion(ctx, doc.ID, "gamma-paid.txt", v2NoDL, "paid", nil); err != nil {
		t.Fatal(err)
	}
	assertNoActiveDeadline(t, sink, doc.ID)

	// Restoring v1 brings the original deadline reminder back.
	if _, err := st.RestoreFileVersion(ctx, doc.ID, 1, nil); err != nil {
		t.Fatal(err)
	}
	assertActiveDeadline(t, sink, doc.ID, "2027-10-01")

	// Replacing with a new deadline updates the reminder.
	if _, err := st.AddFileVersion(ctx, doc.ID, "gamma-rev.txt", v4NewDL, "revised", nil); err != nil {
		t.Fatal(err)
	}
	assertActiveDeadline(t, sink, doc.ID, "2027-11-15")

	// Restoring v2 (no deadline) removes the reminder again.
	if _, err := st.RestoreFileVersion(ctx, doc.ID, 2, nil); err != nil {
		t.Fatal(err)
	}
	assertNoActiveDeadline(t, sink, doc.ID)

	// Splitting latest version with a deadline off a parent whose prior version had none removes parent's reminder.
	parent, err := st.Ingest(ctx, "parent-v1.txt", v2NoDL, nil)
	if err != nil {
		t.Fatal(err)
	}
	assertNoActiveDeadline(t, sink, parent.ID)
	if _, err := st.AddFileVersion(ctx, parent.ID, "parent-v2.txt", v4NewDL, "v2 with deadline", nil); err != nil {
		t.Fatal(err)
	}
	assertActiveDeadline(t, sink, parent.ID, "2027-11-15")

	split, err := st.SplitFileVersion(ctx, parent.ID, 2, nil)
	if err != nil {
		t.Fatal(err)
	}
	assertActiveDeadline(t, sink, split.Document.ID, "2027-11-15")
	assertNoActiveDeadline(t, sink, parent.ID)
}
