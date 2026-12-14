// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package todos

import (
	"errors"
	"strings"
	"time"

	syncpkg "github.com/tobias-nawa/tona/app/internal/sync"
)

// List returns aggregated shared todos filtered by view/listName, plus live counts and lists.
func (s *Store) List(view, listName string) (ListResponse, error) {
	all, explicitLists, err := s.collectAllShared(false)
	if err != nil {
		return ListResponse{}, err
	}
	counts := computeCounts(all)
	lists := buildListEntries(all, explicitLists)
	filtered := filterByView(all, view, listName)
	sortTodos(filtered)
	return ListResponse{Todos: filtered, Counts: counts, Lists: lists}, nil
}

// Get returns one shared todo by ID (manual, note-backed, or document-deadline) using direct prefix dispatch.
func (s *Store) Get(id string) (Todo, error) {
	return s.getByID(id)
}

// Create inserts a manual or AI-captured todo, parsing quick-add syntax when Raw is given.
func (s *Store) Create(in CreateInput) (Todo, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.checkMaxTodosLocked(); err != nil {
		return Todo{}, err
	}
	now := s.now()
	existingLists, err := s.listNamesLocked()
	if err != nil {
		return Todo{}, err
	}
	t, err := buildNewTodo(in, now, existingLists)
	if err != nil {
		return Todo{}, err
	}
	if err := ensureIDAvailableExec(s.db, t.ID); err != nil {
		return Todo{}, err
	}
	ts := now.UTC().Format(syncpkg.FixedNanoLayout)
	sortKey, err := s.resolveCreateSortKeyLocked(t.ID, in.SortKey, ts, now)
	if err != nil {
		return Todo{}, err
	}
	t.SortKey = sortKey
	t.FieldClocks = initialFieldClocks(ts)
	if err := s.insertTodoTxLocked(&t, now); err != nil {
		return Todo{}, err
	}
	return t, nil
}

func resolveNewFields(in CreateInput, now time.Time, existingLists []string) (title, dueDate, listName string, err error) {
	title, dueDate, listName = in.Title, strings.TrimSpace(in.DueDate), in.ListName
	if strings.TrimSpace(in.Raw) != "" {
		parsed := ParseQuickAdd(in.Raw, now, existingLists)
		if strings.TrimSpace(title) == "" {
			title = parsed.Title
		}
		if dueDate == "" && strings.TrimSpace(in.DueBucket) == "" {
			dueDate = parsed.DueDate
		}
		if strings.TrimSpace(listName) == "" {
			listName = parsed.ListName
		}
	}
	if dueDate == "" && strings.TrimSpace(in.DueBucket) != "" {
		d, ok := DateForBucket(in.DueBucket, now)
		if !ok {
			return "", "", "", ErrInvalid
		}
		dueDate = d
	}
	if dueDate != "" {
		if _, err := time.Parse("2006-01-02", dueDate); err != nil {
			return "", "", "", ErrInvalid
		}
	}
	return title, dueDate, listName, nil
}

func buildNewTodo(in CreateInput, now time.Time, existingLists []string) (Todo, error) {
	id, err := resolveNewID(in.ID)
	if err != nil {
		return Todo{}, err
	}
	title, dueDate, listName, err := resolveNewFields(in, now, existingLists)
	if err != nil {
		return Todo{}, err
	}
	cleanT, err := cleanTitle(title)
	if err != nil {
		return Todo{}, err
	}
	cleanL, err := cleanListName(listName)
	if err != nil {
		return Todo{}, err
	}
	subs, err := cleanSubtasks(in.Subtasks)
	if err != nil {
		return Todo{}, err
	}
	scope, err := normalizeScope(in.Scope)
	if err != nil {
		return Todo{}, err
	}
	kind, err := normalizeCreateSourceKind(in.SourceKind)
	if err != nil {
		return Todo{}, err
	}
	bucket, label := BucketForDate(dueDate, now)
	return Todo{
		ID:          id,
		Title:       cleanT,
		DueDate:     dueDate,
		DueBucket:   bucket,
		DueLabel:    label,
		ListName:    cleanL,
		Priority:    clampPriority(in.Priority),
		Notes:       truncateRunes(strings.TrimSpace(in.Notes), MaxNotes),
		Done:        in.Done,
		Subtasks:    subs,
		SourceKind:  kind,
		SourceRef:   strings.TrimSpace(in.SourceRef),
		SourceLabel: truncateRunes(strings.TrimSpace(in.SourceLabel), 120),
		Excerpt:     truncateRunes(strings.TrimSpace(in.Excerpt), MaxExcerpt),
		Scope:       scope,
		ScopeOwner:  strings.TrimSpace(in.ScopeOwner),
		CreatedAt:   now,
		UpdatedAt:   now,
	}, nil
}

func resolveNewID(raw string) (string, error) {
	id := strings.TrimSpace(raw)
	if id == "" {
		return newID(), nil
	}
	if !ValidClientID(id) {
		return "", ErrInvalid
	}
	return id, nil
}

func clampPriority(p int) int {
	if p < 0 {
		return 0
	}
	if p > 4 {
		return 4
	}
	return p
}

// Update edits a manual, note-backed, or document-deadline todo. Changes to note-backed todos sync 2-way to Markdown.
func (s *Store) Update(id string, in UpdateInput) (Todo, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	now := s.now()
	cur, err := s.getByIDLocked(id, now)
	if err != nil {
		return Todo{}, err
	}
	return s.updateLoadedLocked(cur, in, now)
}

func (s *Store) updateLoadedLocked(cur Todo, in UpdateInput, now time.Time) (Todo, error) {
	updated, titleChanged, err := applyUpdate(cur, in, now)
	if err != nil {
		return Todo{}, err
	}
	if cur.SourceKind == SourceNote && (updated.Done != cur.Done || titleChanged) {
		var newTitle *string
		if titleChanged {
			newTitle = &updated.Title
		}
		if err := syncNoteCheckbox(s.notes, cur.SourceRef, cur.Title, updated.Done, newTitle); err != nil {
			return Todo{}, err
		}
	}
	if updated.SortKey == "" {
		sk, err := s.resolveCreateSortKeyLocked(updated.ID, "", now.UTC().Format(syncpkg.FixedNanoLayout), now)
		if err != nil {
			return Todo{}, err
		}
		updated.SortKey = sk
	}
	if err := s.persistTodoTxLocked(&updated, false, now); err != nil {
		return Todo{}, err
	}
	return updated, nil
}

// Toggle flips the done state of a todo (including 2-way note Markdown sync).
func (s *Store) Toggle(id string) (Todo, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	now := s.now()
	cur, err := s.getByIDLocked(id, now)
	if err != nil {
		return Todo{}, err
	}
	next := !cur.Done
	return s.updateLoadedLocked(cur, UpdateInput{Done: &next}, now)
}

// Delete soft-deletes a manual/AI todo with a sync tombstone or dismisses a virtual note/document todo.
func (s *Store) Delete(id string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	now := s.now()
	cur, err := s.getByIDLocked(id, now)
	if err != nil {
		return err
	}
	ts := now.UTC().Format(syncpkg.FixedNanoLayout)
	cur.DeletedAt = ts
	cur.UpdatedAt = now
	cur.FieldClocks = cloneClocks(cur.FieldClocks)
	cur.FieldClocks["deleted_at"] = ts
	dismissed := cur.SourceKind != SourceManual && cur.SourceKind != SourceAI
	if err := s.persistTodoTxLocked(&cur, dismissed, now); err != nil {
		return err
	}
	if dismissed {
		s.invalidateVirtSyncLocked()
	}
	return nil
}

func (s *Store) checkMaxTodosLocked() error {
	var count int
	if err := s.db.QueryRow(`SELECT COUNT(*) FROM todos WHERE dismissed = 0 AND deleted_at = ''`).Scan(&count); err != nil {
		return err
	}
	limit := s.maxTodos
	if limit <= 0 {
		limit = MaxTodos
	}
	if count >= limit {
		return ErrTooMany
	}
	return nil
}

// Restore restores a previously deleted manual todo or undismisses a virtual todo from its stored row.
func (s *Store) Restore(t Todo) (Todo, error) {
	if err := validateRestoreInput(t); err != nil {
		return Todo{}, err
	}
	id := strings.TrimSpace(t.ID)
	s.mu.Lock()
	defer s.mu.Unlock()
	now := s.now()
	row, exists, err := s.loadStoredByIDLocked(id, now)
	if err != nil {
		return Todo{}, err
	}
	if !exists || (!row.dismissed && row.todo.DeletedAt == "") {
		return Todo{}, ErrNotFound
	}
	if row.todo.Scope == ScopeLocal || !s.isVirtualRowVisibleLocked(row, now) {
		return Todo{}, ErrLocalHidden
	}
	if err := s.checkMaxTodosLocked(); err != nil {
		return Todo{}, err
	}
	return s.restoreStoredRowLocked(row.todo, now)
}

func (s *Store) restoreStoredRowLocked(cur Todo, now time.Time) (Todo, error) {
	ts := now.UTC().Format(syncpkg.FixedNanoLayout)
	cur.UpdatedAt = now
	cur.DeletedAt = ""
	if cur.CreatedAt.IsZero() {
		cur.CreatedAt = now
	}
	if cur.Scope == "" {
		cur.Scope = ScopeShared
	}
	if cur.SortKey == "" || !syncpkg.Valid(cur.SortKey) {
		sk, err := s.resolveCreateSortKeyLocked(cur.ID, "", ts, now)
		if err != nil {
			return Todo{}, err
		}
		cur.SortKey = sk
	}
	cur.FieldClocks = cloneClocks(cur.FieldClocks)
	cur.FieldClocks["deleted_at"] = ts
	cur.DueBucket, cur.DueLabel = BucketForDate(cur.DueDate, now)
	if err := s.persistTodoTxLocked(&cur, false, now); err != nil {
		return Todo{}, err
	}
	if isVirtualTodo(cur) {
		s.invalidateVirtSyncLocked()
	}
	return cur, nil
}

// CreateList adds a named user list if it does not already exist.
func (s *Store) CreateList(name string) (ListEntry, error) {
	clean, err := cleanListName(name)
	if err != nil || clean == "" {
		return ListEntry{}, ErrInvalid
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	now := s.now()
	if err := s.ensureListLocked(clean, now); err != nil {
		return ListEntry{}, err
	}
	return ListEntry{Name: clean, CreatedAt: now}, nil
}

func applyUpdate(cur Todo, in UpdateInput, now time.Time) (Todo, bool, error) {
	out := cur
	out.FieldClocks = cloneClocks(cur.FieldClocks)
	ts := now.UTC().Format(syncpkg.FixedNanoLayout)
	titleChanged, err := applyCoreUpdate(&out, cur.Title, in, now, ts)
	if err != nil {
		return Todo{}, false, err
	}
	if err := applyExtraUpdate(&out, in, ts); err != nil {
		return Todo{}, false, err
	}
	out.DueBucket, out.DueLabel = BucketForDate(out.DueDate, now)
	out.UpdatedAt = now
	return out, titleChanged, nil
}

func applyCoreUpdate(out *Todo, prevTitle string, in UpdateInput, now time.Time, ts string) (bool, error) {
	titleChanged := false
	if in.Title != nil {
		t, err := cleanTitle(*in.Title)
		if err != nil {
			return false, err
		}
		titleChanged = t != prevTitle
		out.Title = t
		out.FieldClocks["title"] = ts
	}
	if in.DueDate != nil {
		d := strings.TrimSpace(*in.DueDate)
		if d != "" {
			if _, err := time.Parse("2006-01-02", d); err != nil {
				return false, ErrInvalid
			}
		}
		out.DueDate = d
		out.FieldClocks["due_date"] = ts
	} else if in.DueBucket != nil {
		d, ok := DateForBucket(*in.DueBucket, now)
		if !ok {
			return false, ErrInvalid
		}
		out.DueDate = d
		out.FieldClocks["due_date"] = ts
	}
	if in.ListName != nil {
		l, err := cleanListName(*in.ListName)
		if err != nil {
			return false, err
		}
		out.ListName = l
		out.FieldClocks["list_name"] = ts
	}
	if in.Done != nil {
		out.Done = *in.Done
		out.FieldClocks["done"] = ts
	}
	return titleChanged, nil
}

func applyExtraUpdate(out *Todo, in UpdateInput, ts string) error {
	if in.Priority != nil {
		out.Priority = clampPriority(*in.Priority)
		out.FieldClocks["priority"] = ts
	}
	if in.Notes != nil {
		out.Notes = truncateRunes(strings.TrimSpace(*in.Notes), MaxNotes)
		out.FieldClocks["notes"] = ts
	}
	if in.SortKey != nil {
		k := strings.TrimSpace(*in.SortKey)
		if !syncpkg.Valid(k) {
			return ErrInvalid
		}
		out.SortKey = k
		out.FieldClocks["sort_key"] = ts
	}
	if in.Subtasks != nil {
		subs, err := cleanSubtasks(*in.Subtasks)
		if err != nil {
			return err
		}
		out.Subtasks = subs
		out.FieldClocks["subtasks"] = ts
	}
	return nil
}

func (s *Store) collectAllShared(strict bool) ([]Todo, []ListEntry, error) {
	s.mu.Lock()
	ns, ds, now := s.notes, s.docs, s.now()
	stored, err := s.loadStoredLocked(now)
	if err != nil {
		s.mu.Unlock()
		return nil, nil, err
	}
	explicitLists, err := s.loadListsLocked()
	s.mu.Unlock()
	if err != nil {
		return nil, nil, err
	}

	byID := make(map[string]storedRow, len(stored))
	for _, r := range stored {
		byID[r.todo.ID] = r
	}
	out := make([]Todo, 0, len(stored))
	for _, r := range stored {
		if r.dismissed || r.todo.DeletedAt != "" || r.todo.Scope == ScopeLocal {
			continue
		}
		if r.todo.SourceKind == SourceNote || r.todo.SourceKind == SourceDoc {
			continue
		}
		out = append(out, r.todo)
	}
	if noteTodos, err := s.scanNoteTodos(ns, now); err != nil {
		if strict {
			return nil, nil, err
		}
	} else {
		out = appendMergedVirtual(out, noteTodos, byID, true, now)
	}
	if docTodos, err := scanDocumentTodos(ds, now); err != nil {
		if strict {
			return nil, nil, err
		}
	} else {
		out = appendMergedVirtual(out, docTodos, byID, false, now)
	}
	return out, explicitLists, nil
}

func appendMergedVirtual(out, items []Todo, byID map[string]storedRow, doneFromLive bool, now time.Time) []Todo {
	for _, it := range items {
		if merged, ok := mergeVirtual(it, byID[it.ID], doneFromLive, now); ok {
			out = append(out, merged)
		}
	}
	return out
}

func mergeVirtual(live Todo, ov storedRow, doneFromLive bool, now time.Time) (Todo, bool) {
	if ov.todo.ID == "" {
		return live, true
	}
	if ov.dismissed || ov.todo.DeletedAt != "" || ov.todo.Scope == ScopeLocal {
		return Todo{}, false
	}
	merged := live
	if !doneFromLive {
		merged.Done = ov.todo.Done
		if ov.todo.Title != "" {
			merged.Title = ov.todo.Title
		}
	}
	merged.DueDate = ov.todo.DueDate
	merged.ListName = ov.todo.ListName
	merged.Priority = ov.todo.Priority
	merged.Notes = ov.todo.Notes
	merged.Subtasks = ov.todo.Subtasks
	merged.SortKey = ov.todo.SortKey
	merged.FieldClocks = ov.todo.FieldClocks
	merged.SyncRev = ov.todo.SyncRev
	merged.DueBucket, merged.DueLabel = BucketForDate(merged.DueDate, now)
	merged.UpdatedAt = ov.todo.UpdatedAt
	return merged, true
}

// IsNotFound reports whether err indicates a missing todo.
func IsNotFound(err error) bool { return errors.Is(err, ErrNotFound) }
