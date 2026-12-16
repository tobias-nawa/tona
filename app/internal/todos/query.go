// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package todos

import (
	"database/sql"
	"errors"
	"slices"
	"strconv"
	"strings"
	"time"

	syncpkg "github.com/tobias-nawa/tona/app/internal/sync"
)

const selectTodoCols = `id, title, due_date, due_bucket, list_name, priority, notes, done, subtasks_json,
	source_kind, source_ref, source_label, excerpt, scope, scope_owner, dismissed,
	sort_key, field_clocks_json, deleted_at, sync_rev, created_at, updated_at`

type storedRow struct {
	todo      Todo
	dismissed bool
}

type rowScanner interface {
	Scan(dest ...any) error
}

// LocalIDs returns the IDs of all persisted local-scoped todos for Lookback session filtering.
func (s *Store) LocalIDs() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	rows, err := s.db.Query(`SELECT id FROM todos WHERE scope = ? ORDER BY id ASC`, ScopeLocal)
	if err != nil {
		return nil
	}
	defer rows.Close()
	var out []string
	for rows.Next() {
		var id string
		if rows.Scan(&id) == nil && id != "" {
			out = append(out, id)
		}
	}
	return out
}

func (s *Store) loadStoredLocked(now time.Time) ([]storedRow, error) {
	rows, err := s.db.Query(`SELECT ` + selectTodoCols + ` FROM todos ORDER BY sort_key ASC, created_at ASC, id ASC`)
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

func (s *Store) loadStoredByIDLocked(id string, now time.Time) (storedRow, bool, error) {
	row := s.db.QueryRow(`SELECT `+selectTodoCols+` FROM todos WHERE id = ?`, id)
	r, err := scanStoredRow(row, now)
	if errors.Is(err, sql.ErrNoRows) {
		return storedRow{}, false, nil
	}
	if err != nil {
		return storedRow{}, false, err
	}
	return r, true, nil
}

func scanStoredRow(rows rowScanner, now time.Time) (storedRow, error) {
	var t Todo
	var doneInt, dismInt int
	var subJSON, clocksJSON, createdStr, updatedStr string
	err := rows.Scan(
		&t.ID, &t.Title, &t.DueDate, &t.DueBucket, &t.ListName, &t.Priority, &t.Notes, &doneInt, &subJSON,
		&t.SourceKind, &t.SourceRef, &t.SourceLabel, &t.Excerpt, &t.Scope, &t.ScopeOwner, &dismInt,
		&t.SortKey, &clocksJSON, &t.DeletedAt, &t.SyncRev, &createdStr, &updatedStr,
	)
	if err != nil {
		return storedRow{}, err
	}
	t.Done = doneInt != 0
	t.Subtasks = parseSubtasks(subJSON)
	t.FieldClocks = parseFieldClocks(clocksJSON)
	t.CreatedAt, _ = time.Parse(time.RFC3339Nano, createdStr)
	t.UpdatedAt, _ = time.Parse(time.RFC3339Nano, updatedStr)
	t.DueBucket, t.DueLabel = BucketForDate(t.DueDate, now)
	return storedRow{todo: t, dismissed: dismInt != 0}, nil
}

func (s *Store) upsertRowLocked(t Todo, dismissed bool) error {
	return upsertRowExec(s.db, t, dismissed)
}

const insertTodoSQL = `INSERT INTO todos (
		id, title, due_date, due_bucket, list_name, priority, notes, done, subtasks_json,
		source_kind, source_ref, source_label, excerpt, scope, scope_owner, dismissed,
		sort_key, field_clocks_json, deleted_at, sync_rev, created_at, updated_at
	) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`

func todoRowArgs(t Todo, dismissed bool) []any {
	doneInt, dismInt := 0, 0
	if t.Done {
		doneInt = 1
	}
	if dismissed {
		dismInt = 1
	}
	return []any{
		t.ID, t.Title, t.DueDate, t.DueBucket, t.ListName, t.Priority, t.Notes, doneInt, marshalSubtasks(t.Subtasks),
		t.SourceKind, t.SourceRef, t.SourceLabel, t.Excerpt, t.Scope, t.ScopeOwner, dismInt,
		t.SortKey, marshalFieldClocks(t.FieldClocks), t.DeletedAt, t.SyncRev,
		t.CreatedAt.UTC().Format(time.RFC3339Nano), t.UpdatedAt.UTC().Format(time.RFC3339Nano),
	}
}

func ensureIDAvailableExec(q sqlExecer, id string) error {
	var one int
	err := q.QueryRow(`SELECT 1 FROM todos WHERE id = ?`, id).Scan(&one)
	if errors.Is(err, sql.ErrNoRows) {
		return nil
	}
	if err != nil {
		return err
	}
	return ErrExists
}

func insertRowExec(q sqlExecer, t Todo, dismissed bool) error {
	_, err := q.Exec(insertTodoSQL, todoRowArgs(t, dismissed)...)
	return err
}

func upsertRowExec(q sqlExecer, t Todo, dismissed bool) error {
	_, err := q.Exec(insertTodoSQL+`
	ON CONFLICT(id) DO UPDATE SET
		title=excluded.title, due_date=excluded.due_date, due_bucket=excluded.due_bucket,
		list_name=excluded.list_name, priority=excluded.priority, notes=excluded.notes,
		done=excluded.done, subtasks_json=excluded.subtasks_json,
		source_kind=excluded.source_kind, source_ref=excluded.source_ref, source_label=excluded.source_label,
		excerpt=excluded.excerpt, scope=excluded.scope, scope_owner=excluded.scope_owner,
		dismissed=excluded.dismissed, sort_key=excluded.sort_key, field_clocks_json=excluded.field_clocks_json,
		deleted_at=excluded.deleted_at, sync_rev=excluded.sync_rev, updated_at=excluded.updated_at`,
		todoRowArgs(t, dismissed)...,
	)
	return err
}

func writeRowExec(q sqlExecer, t Todo, dismissed, createOnly bool) error {
	if createOnly {
		return insertRowExec(q, t, dismissed)
	}
	return upsertRowExec(q, t, dismissed)
}

func (s *Store) persistTodoTxLocked(t *Todo, dismissed bool, now time.Time) error {
	return s.writeTodoTxLocked(t, dismissed, false, now)
}

func (s *Store) insertTodoTxLocked(t *Todo, now time.Time) error {
	return s.writeTodoTxLocked(t, false, true, now)
}

func (s *Store) writeTodoTxLocked(t *Todo, dismissed, createOnly bool, now time.Time) error {
	write := func(q sqlExecer, rev int64) error {
		if createOnly {
			if err := ensureIDAvailableExec(q, t.ID); err != nil {
				return err
			}
		}
		t.SyncRev = rev
		if err := writeRowExec(q, *t, dismissed, createOnly); err != nil {
			return err
		}
		if !dismissed && t.DeletedAt == "" && t.ListName != "" && t.Scope != ScopeLocal {
			_ = ensureListExec(q, t.ListName, now)
		}
		return nil
	}
	if t.Scope == ScopeLocal {
		return s.withImmediateTxLocked(func(q sqlExecer) error {
			return write(q, 0)
		})
	}
	if s.sync != nil {
		_, err := s.sync.CommitRev(func(rev int64) error {
			return s.withImmediateTxLocked(func(q sqlExecer) error {
				return write(q, rev)
			})
		})
		return err
	}
	return s.withImmediateTxLocked(func(q sqlExecer) error {
		rev, err := nextSyncRevExec(q)
		if err != nil {
			return err
		}
		return write(q, rev)
	})
}

type sqlExecer interface {
	Query(query string, args ...any) (*sql.Rows, error)
	QueryRow(query string, args ...any) *sql.Row
	Exec(query string, args ...any) (sql.Result, error)
}

func (s *Store) readSyncCursorLocked() (int64, error) {
	return readSyncCursorExec(s.db)
}

func readSyncCursorExec(q sqlExecer) (int64, error) {
	var raw string
	err := q.QueryRow(`SELECT value FROM sync_meta WHERE key = 'seq'`).Scan(&raw)
	if errors.Is(err, sql.ErrNoRows) {
		return 0, nil
	}
	if err != nil {
		return 0, err
	}
	seq, err := strconv.ParseInt(strings.TrimSpace(raw), 10, 64)
	if err != nil || seq < 0 {
		return 0, nil
	}
	return seq, nil
}

func (s *Store) nextSyncRevLocked() (int64, error) {
	return nextSyncRevExec(s.db)
}

func nextSyncRevExec(q sqlExecer) (int64, error) {
	cur, err := readSyncCursorExec(q)
	if err != nil {
		return 0, err
	}
	next := cur + 1
	_, err = q.Exec(
		`INSERT INTO sync_meta (key, value) VALUES ('seq', ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value`,
		strconv.FormatInt(next, 10),
	)
	if err != nil {
		return 0, err
	}
	return next, nil
}

func (s *Store) ensureListLocked(name string, now time.Time) error {
	return ensureListExec(s.db, name, now)
}

func ensureListExec(q sqlExecer, name string, now time.Time) error {
	_, err := q.Exec(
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
		if c := compareSortKeys(a.SortKey, b.SortKey); c != 0 {
			return c
		}
		if a.DueDate != b.DueDate {
			return strings.Compare(a.DueDate, b.DueDate)
		}
		if !a.CreatedAt.Equal(b.CreatedAt) {
			if a.CreatedAt.Before(b.CreatedAt) {
				return -1
			}
			return 1
		}
		return strings.Compare(a.ID, b.ID)
	})
}

func compareSortKeys(a, b string) int {
	switch {
	case a == "" && b == "":
		return 0
	case a == "":
		return 1
	case b == "":
		return -1
	default:
		return strings.Compare(a, b)
	}
}

func validateRestoreInput(t Todo) error {
	if strings.TrimSpace(t.ID) == "" {
		return ErrInvalid
	}
	if t.Title != "" {
		if _, err := cleanTitle(t.Title); err != nil {
			return err
		}
	}
	if d := strings.TrimSpace(t.DueDate); d != "" {
		if _, err := time.Parse("2006-01-02", d); err != nil {
			return ErrInvalid
		}
	}
	return validateRestoreMeta(t)
}

// validateRestoreMeta skips the list name: Restore reloads the stored row and ignores display
// fields, and a listed todo can carry a derived list name that is not valid as input.
func validateRestoreMeta(t Todo) error {
	if len(t.Subtasks) > 0 {
		if _, err := cleanSubtasks(t.Subtasks); err != nil {
			return err
		}
	}
	if strings.TrimSpace(t.Scope) != "" {
		if _, err := normalizeScope(t.Scope); err != nil {
			return err
		}
	}
	if k := strings.TrimSpace(t.SortKey); k != "" && !syncpkg.Valid(k) {
		return ErrInvalid
	}
	return nil
}
