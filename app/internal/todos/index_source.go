// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package todos

import (
	"fmt"
	"hash/fnv"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/index"
)

// IndexTodos returns the todos that the search finds: the shared todos typed in or captured by the model. A todo that
// comes from a note checkbox or a document deadline is found through its note or document, and a todo of one chat
// (local scope) stays out of the shared search.
func (s *Store) IndexTodos() ([]index.TodoEntry, error) {
	s.mu.Lock()
	rows, err := s.loadStoredLocked(s.now())
	s.mu.Unlock()
	if err != nil {
		return nil, err
	}
	out := make([]index.TodoEntry, 0, len(rows))
	for _, r := range rows {
		t := r.todo
		if r.dismissed || t.DeletedAt != "" || t.Scope == ScopeLocal || t.SourceKind == SourceNote || t.SourceKind == SourceDoc {
			continue
		}
		text := todoText(t)
		h := fnv.New64a()
		_, _ = h.Write([]byte(text))
		out = append(out, index.TodoEntry{ID: t.ID, Ver: fmt.Sprintf("%x:%t", h.Sum64(), t.Done), Title: t.Title, Text: text})
	}
	return out, nil
}

func todoText(t Todo) string {
	parts := []string{t.Title}
	if t.Notes != "" {
		parts = append(parts, t.Notes)
	}
	for _, st := range t.Subtasks {
		parts = append(parts, st.Text)
	}
	if t.ListName != "" {
		parts = append(parts, t.ListName)
	}
	return strings.Join(parts, "\n")
}

// Gen changes when a todo is added, edited, completed, dismissed or removed, so the search index refreshes before it
// answers. It is a fingerprint of the table, not a counter: every writer of the table, also the sync of the phone
// apps, is covered without a hook in each of them.
func (s *Store) Gen() uint64 {
	var n, done, dismissed, deleted, size int64
	var newest string
	row := s.db.QueryRow(`SELECT COUNT(*), COALESCE(MAX(updated_at), ''), COALESCE(SUM(done), 0),
		COALESCE(SUM(dismissed), 0), COALESCE(SUM(deleted_at != ''), 0),
		COALESCE(SUM(length(title) + length(notes) + length(subtasks_json) + length(list_name)), 0) FROM todos`)
	if err := row.Scan(&n, &newest, &done, &dismissed, &deleted, &size); err != nil {
		return 0
	}
	h := fnv.New64a()
	fmt.Fprintf(h, "%d|%s|%d|%d|%d|%d", n, newest, done, dismissed, deleted, size)
	return h.Sum64()
}
