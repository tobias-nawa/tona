// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package todos

import (
	"database/sql"
	"slices"
	"strings"
	"time"
)

const selectTodoCols = `id, title, due_date, due_bucket, list_name, done, subtasks_json,
	source_kind, source_ref, source_label, excerpt, scope, scope_owner, dismissed, created_at, updated_at`

type storedRow struct {
	todo      Todo
	dismissed bool
}

func (s *Store) loadStoredLocked(now time.Time) ([]storedRow, error) {
	rows, err := s.db.Query(`SELECT ` + selectTodoCols + ` FROM todos ORDER BY created_at DESC, id ASC`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []storedRow
	for rows.Next() {
		r, err := scanStoredRow(rows, now)
		if err != nil {
			return nil, err
		}
		out = append(out, r)
	}
	return out, rows.Err()
}

func scanStoredRow(rows *sql.Rows, now time.Time) (storedRow, error) {
	var t Todo
	var doneInt, dismInt int
	var subJSON, createdStr, updatedStr string
	err := rows.Scan(
		&t.ID, &t.Title, &t.DueDate, &t.DueBucket, &t.ListName, &doneInt, &subJSON,
		&t.SourceKind, &t.SourceRef, &t.SourceLabel, &t.Excerpt, &t.Scope, &t.ScopeOwner,
		&dismInt, &createdStr, &updatedStr,
	)
	if err != nil {
		return storedRow{}, err
	}
	t.Done = doneInt != 0
	t.Subtasks = parseSubtasks(subJSON)
	t.CreatedAt, _ = time.Parse(time.RFC3339Nano, createdStr)
	t.UpdatedAt, _ = time.Parse(time.RFC3339Nano, updatedStr)
	t.DueBucket, t.DueLabel = BucketForDate(t.DueDate, now)
	return storedRow{todo: t, dismissed: dismInt != 0}, nil
}

func (s *Store) upsertRowLocked(t Todo, dismissed bool) error {
	doneInt, dismInt := 0, 0
	if t.Done {
		doneInt = 1
	}
	if dismissed {
		dismInt = 1
	}
	_, err := s.db.Exec(`INSERT INTO todos (
		id, title, due_date, due_bucket, list_name, done, subtasks_json,
		source_kind, source_ref, source_label, excerpt, scope, scope_owner, dismissed, created_at, updated_at
	) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
	ON CONFLICT(id) DO UPDATE SET
		title=excluded.title, due_date=excluded.due_date, due_bucket=excluded.due_bucket,
		list_name=excluded.list_name, done=excluded.done, subtasks_json=excluded.subtasks_json,
		source_kind=excluded.source_kind, source_ref=excluded.source_ref, source_label=excluded.source_label,
		excerpt=excluded.excerpt, scope=excluded.scope, scope_owner=excluded.scope_owner,
		dismissed=excluded.dismissed, updated_at=excluded.updated_at`,
		t.ID, t.Title, t.DueDate, t.DueBucket, t.ListName, doneInt, marshalSubtasks(t.Subtasks),
		t.SourceKind, t.SourceRef, t.SourceLabel, t.Excerpt, t.Scope, t.ScopeOwner, dismInt,
		t.CreatedAt.UTC().Format(time.RFC3339Nano), t.UpdatedAt.UTC().Format(time.RFC3339Nano),
	)
	return err
}

func (s *Store) ensureListLocked(name string, now time.Time) error {
	_, err := s.db.Exec(
		`INSERT OR IGNORE INTO todo_lists (name, created_at) VALUES (?, ?)`,
		name, now.UTC().Format(time.RFC3339Nano),
	)
	return err
}

func (s *Store) listNamesLocked() ([]string, error) {
	lists, err := s.loadListsLocked()
	if err != nil {
		return nil, err
	}
	names := make([]string, len(lists))
	for i, l := range lists {
		names[i] = l.Name
	}
	return names, nil
}

func (s *Store) loadListsLocked() ([]ListEntry, error) {
	rows, err := s.db.Query(`SELECT name, created_at FROM todo_lists ORDER BY LOWER(name) ASC, name ASC`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []ListEntry
	for rows.Next() {
		var e ListEntry
		var created string
		if err := rows.Scan(&e.Name, &created); err != nil {
			return nil, err
		}
		e.CreatedAt, _ = time.Parse(time.RFC3339Nano, created)
		out = append(out, e)
	}
	return out, rows.Err()
}

func computeCounts(all []Todo) Counts {
	var c Counts
	for _, t := range all {
		if t.Done {
			c.Completed++
			continue
		}
		c.All++
		if t.DueBucket == BucketOverdue || t.DueBucket == BucketToday {
			c.Today++
		}
		if t.DueBucket != BucketNone {
			c.Upcoming++
		}
	}
	return c
}

func buildListEntries(all []Todo, explicit []ListEntry) []ListEntry {
	byLow := map[string]ListEntry{}
	for _, l := range explicit {
		byLow[strings.ToLower(l.Name)] = l
	}
	for _, t := range all {
		if t.ListName == "" {
			continue
		}
		low := strings.ToLower(t.ListName)
		entry, ok := byLow[low]
		if !ok {
			entry = ListEntry{Name: t.ListName}
		}
		if !t.Done {
			entry.Count++
		}
		byLow[low] = entry
	}
	out := make([]ListEntry, 0, len(byLow))
	for _, e := range byLow {
		out = append(out, e)
	}
	slices.SortFunc(out, func(a, b ListEntry) int {
		if c := strings.Compare(strings.ToLower(a.Name), strings.ToLower(b.Name)); c != 0 {
			return c
		}
		return strings.Compare(a.Name, b.Name)
	})
	return out
}

func filterByView(all []Todo, view, listName string) []Todo {
	v := strings.ToLower(strings.TrimSpace(view))
	targetList := strings.TrimSpace(listName)
	out := make([]Todo, 0, len(all))
	for _, t := range all {
		if matchesView(t, v, targetList) {
			out = append(out, t)
		}
	}
	return out
}

func matchesView(t Todo, view, targetList string) bool {
	if view == "completed" {
		return t.Done
	}
	if t.Done {
		return false
	}
	switch view {
	case "", "today":
		return t.DueBucket == BucketOverdue || t.DueBucket == BucketToday
	case "upcoming":
		return t.DueBucket != BucketNone
	case "list":
		return strings.EqualFold(t.ListName, targetList)
	default:
		return true
	}
}

func bucketRank(b string) int {
	switch b {
	case BucketOverdue:
		return 0
	case BucketToday:
		return 1
	case BucketTomorrow:
		return 2
	case BucketWeek:
		return 3
	default:
		return 4
	}
}

func sortTodos(list []Todo) {
	slices.SortFunc(list, func(a, b Todo) int {
		if ra, rb := bucketRank(a.DueBucket), bucketRank(b.DueBucket); ra != rb {
			return ra - rb
		}
		if a.DueDate != b.DueDate {
			return strings.Compare(a.DueDate, b.DueDate)
		}
		if !a.UpdatedAt.Equal(b.UpdatedAt) {
			if a.UpdatedAt.After(b.UpdatedAt) {
				return -1
			}
			return 1
		}
		return strings.Compare(a.ID, b.ID)
	})
}
