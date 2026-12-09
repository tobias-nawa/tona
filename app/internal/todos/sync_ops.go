// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package todos

import (
	"maps"
	"strings"
	"time"

	syncpkg "github.com/tobias-nawa/tona/app/internal/sync"
)

// SyncTodoPayload holds optional todo fields sent by todo.upsert and todo.patch sync operations.
type SyncTodoPayload struct {
	ID          string     `json:"id,omitempty"`
	Title       *string    `json:"title,omitempty"`
	DueDate     *string    `json:"due_date,omitempty"`
	DueBucket   *string    `json:"due_bucket,omitempty"`
	ListName    *string    `json:"list_name,omitempty"`
	Priority    *int       `json:"priority,omitempty"`
	Notes       *string    `json:"notes,omitempty"`
	Done        *bool      `json:"done,omitempty"`
	Subtasks    *[]Subtask `json:"subtasks,omitempty"`
	SortKey     *string    `json:"sort_key,omitempty"`
	Excerpt     *string    `json:"excerpt,omitempty"`
	SourceKind  *string    `json:"source_kind,omitempty"`
	SourceRef   *string    `json:"source_ref,omitempty"`
	SourceLabel *string    `json:"source_label,omitempty"`
}

func cloneClocks(in map[string]string) map[string]string {
	out := make(map[string]string, len(in)+2)
	maps.Copy(out, in)
	return out
}

func initialFieldClocks(ts string) map[string]string {
	return map[string]string{
		"title":     ts,
		"done":      ts,
		"due_date":  ts,
		"priority":  ts,
		"list_name": ts,
		"notes":     ts,
		"sort_key":  ts,
		"subtasks":  ts,
		"excerpt":   ts,
	}
}

// ApplySyncUpsert creates a new todo with a client-supplied ID or merges fields into an existing todo using LWW.
func (s *Store) ApplySyncUpsert(entityID string, p SyncTodoPayload, clientTS string) (Todo, error) {
	id := strings.TrimSpace(entityID)
	if id == "" {
		id = strings.TrimSpace(p.ID)
	}
	if id == "" {
		return Todo{}, ErrInvalid
	}
	s.mu.Lock()
	now := s.now()
	row, exists, err := s.loadStoredByIDLocked(id, now)
	s.mu.Unlock()
	if err != nil {
		return Todo{}, err
	}
	if exists {
		return s.mergeExistingSyncTodo(row, p, clientTS, true)
	}
	if !ValidClientID(id) {
		return Todo{}, ErrInvalid
	}
	return s.createFromSyncPayload(id, p, clientTS)
}

func (s *Store) createFromSyncPayload(id string, p SyncTodoPayload, clientTS string) (Todo, error) {
	if p.Title == nil {
		return Todo{}, ErrInvalid
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	now := s.now()
	existingLists, err := s.listNamesLocked()
	if err != nil {
		return Todo{}, err
	}
	in := CreateInput{ID: id, Title: *p.Title}
	fillCreateInputFromPayload(&in, p)
	t, err := buildNewTodo(in, now, existingLists)
	if err != nil {
		return Todo{}, err
	}
	reqKey := ""
	if p.SortKey != nil {
		reqKey = *p.SortKey
	}
	sk, err := s.resolveCreateSortKeyLocked(t.ID, reqKey)
	if err != nil {
		return Todo{}, err
	}
	t.SortKey = sk
	t.FieldClocks = initialFieldClocks(clientTS)
	rev, err := s.nextSyncRevLocked()
	if err != nil {
		return Todo{}, err
	}
	t.SyncRev = rev
	if err := s.upsertRowLocked(t, false); err != nil {
		return Todo{}, err
	}
	if t.ListName != "" {
		_ = s.ensureListLocked(t.ListName, now)
	}
	return t, nil
}

func fillCreateInputFromPayload(in *CreateInput, p SyncTodoPayload) {
	if p.DueDate != nil {
		in.DueDate = *p.DueDate
	}
	if p.DueBucket != nil {
		in.DueBucket = *p.DueBucket
	}
	if p.ListName != nil {
		in.ListName = *p.ListName
	}
	if p.Priority != nil {
		in.Priority = *p.Priority
	}
	if p.Notes != nil {
		in.Notes = *p.Notes
	}
	if p.Done != nil {
		in.Done = *p.Done
	}
	if p.Subtasks != nil {
		in.Subtasks = *p.Subtasks
	}
	if p.Excerpt != nil {
		in.Excerpt = *p.Excerpt
	}
	if p.SourceKind != nil {
		in.SourceKind = *p.SourceKind
	}
	if p.SourceRef != nil {
		in.SourceRef = *p.SourceRef
	}
	if p.SourceLabel != nil {
		in.SourceLabel = *p.SourceLabel
	}
}

// ApplySyncPatch applies field-level LWW updates to an existing todo.
func (s *Store) ApplySyncPatch(entityID string, p SyncTodoPayload, clientTS string) (Todo, error) {
	id := strings.TrimSpace(entityID)
	if id == "" {
		return Todo{}, ErrInvalid
	}
	row, err := s.resolveSyncTarget(id)
	if err != nil {
		return Todo{}, err
	}
	return s.mergeExistingSyncTodo(row, p, clientTS, false)
}

func (s *Store) resolveSyncTarget(id string) (storedRow, error) {
	s.mu.Lock()
	now := s.now()
	row, exists, err := s.loadStoredByIDLocked(id, now)
	s.mu.Unlock()
	if err != nil {
		return storedRow{}, err
	}
	if exists {
		return row, nil
	}
	virt, err := s.Get(id)
	if err != nil {
		return storedRow{}, err
	}
	return storedRow{todo: virt}, nil
}

func (s *Store) mergeExistingSyncTodo(row storedRow, p SyncTodoPayload, clientTS string, allowRevive bool) (Todo, error) {
	if row.todo.Scope == ScopeLocal {
		return Todo{}, ErrLocalHidden
	}
	s.mu.Lock()
	ns := s.notes
	now := s.now()
	s.mu.Unlock()

	merged, titleChanged, err := applyLWWPayload(row.todo, p, clientTS, now)
	if err != nil {
		return Todo{}, err
	}
	dismissed := row.dismissed
	if allowRevive && merged.DeletedAt != "" && syncpkg.CompareTS(clientTS, merged.FieldClocks["deleted_at"]) >= 0 {
		merged.DeletedAt = ""
		dismissed = false
		merged.FieldClocks["deleted_at"] = clientTS
	}
	if row.todo.SourceKind == SourceNote && (merged.Done != row.todo.Done || titleChanged) {
		var newTitle *string
		if titleChanged {
			newTitle = &merged.Title
		}
		if err := syncNoteCheckbox(ns, row.todo.SourceRef, row.todo.Title, merged.Done, newTitle); err != nil {
			return Todo{}, err
		}
	}
	return s.persistSyncMerged(merged, p.SortKey, clientTS, dismissed, now)
}

func (s *Store) persistSyncMerged(merged Todo, reqSortKey *string, clientTS string, dismissed bool, now time.Time) (Todo, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if reqSortKey != nil && syncpkg.CompareTS(clientTS, merged.FieldClocks["sort_key"]) >= 0 {
		sk, err := s.resolveCreateSortKeyLocked(merged.ID, *reqSortKey)
		if err != nil {
			return Todo{}, err
		}
		merged.SortKey = sk
		merged.FieldClocks["sort_key"] = clientTS
	} else if merged.SortKey == "" {
		sk, err := s.resolveCreateSortKeyLocked(merged.ID, "")
		if err != nil {
			return Todo{}, err
		}
		merged.SortKey = sk
	}
	rev, err := s.nextSyncRevLocked()
	if err != nil {
		return Todo{}, err
	}
	merged.SyncRev = rev
	merged.UpdatedAt = now
	if err := s.upsertRowLocked(merged, dismissed); err != nil {
		return Todo{}, err
	}
	if merged.ListName != "" {
		_ = s.ensureListLocked(merged.ListName, now)
	}
	return merged, nil
}

func applyLWWPayload(cur Todo, p SyncTodoPayload, clientTS string, now time.Time) (Todo, bool, error) {
	out := cur
	out.FieldClocks = cloneClocks(cur.FieldClocks)
	titleChanged, err := applyLWWCore(&out, cur.Title, p, clientTS, now)
	if err != nil {
		return Todo{}, false, err
	}
	if err := applyLWWExtra(&out, p, clientTS); err != nil {
		return Todo{}, false, err
	}
	out.DueBucket, out.DueLabel = BucketForDate(out.DueDate, now)
	return out, titleChanged, nil
}

func applyLWWCore(out *Todo, prevTitle string, p SyncTodoPayload, ts string, now time.Time) (bool, error) {
	titleChanged := false
	if p.Title != nil && syncpkg.CompareTS(ts, out.FieldClocks["title"]) >= 0 {
		t, err := cleanTitle(*p.Title)
		if err != nil {
			return false, err
		}
		titleChanged = t != prevTitle
		out.Title = t
		out.FieldClocks["title"] = ts
	}
	if p.Done != nil && syncpkg.CompareTS(ts, out.FieldClocks["done"]) >= 0 {
		out.Done = *p.Done
		out.FieldClocks["done"] = ts
	}
	if err := applyLWWDueDate(out, p, ts, now); err != nil {
		return false, err
	}
	if p.ListName != nil && syncpkg.CompareTS(ts, out.FieldClocks["list_name"]) >= 0 {
		l, err := cleanListName(*p.ListName)
		if err != nil {
			return false, err
		}
		out.ListName = l
		out.FieldClocks["list_name"] = ts
	}
	return titleChanged, nil
}

func applyLWWDueDate(out *Todo, p SyncTodoPayload, ts string, now time.Time) error {
	if syncpkg.CompareTS(ts, out.FieldClocks["due_date"]) < 0 {
		return nil
	}
	if p.DueDate != nil {
		d := strings.TrimSpace(*p.DueDate)
		if d != "" {
			if _, err := time.Parse("2006-01-02", d); err != nil {
				return ErrInvalid
			}
		}
		out.DueDate = d
		out.FieldClocks["due_date"] = ts
		return nil
	}
	if p.DueBucket != nil {
		d, ok := DateForBucket(*p.DueBucket, now)
		if !ok {
			return ErrInvalid
		}
		out.DueDate = d
		out.FieldClocks["due_date"] = ts
	}
	return nil
}

func applyLWWExtra(out *Todo, p SyncTodoPayload, ts string) error {
	if p.Priority != nil && syncpkg.CompareTS(ts, out.FieldClocks["priority"]) >= 0 {
		out.Priority = clampPriority(*p.Priority)
		out.FieldClocks["priority"] = ts
	}
	if p.Notes != nil && syncpkg.CompareTS(ts, out.FieldClocks["notes"]) >= 0 {
		out.Notes = truncateRunes(strings.TrimSpace(*p.Notes), MaxNotes)
		out.FieldClocks["notes"] = ts
	}
	if p.Excerpt != nil && syncpkg.CompareTS(ts, out.FieldClocks["excerpt"]) >= 0 {
		out.Excerpt = truncateRunes(strings.TrimSpace(*p.Excerpt), MaxExcerpt)
		out.FieldClocks["excerpt"] = ts
	}
	if p.Subtasks != nil && syncpkg.CompareTS(ts, out.FieldClocks["subtasks"]) >= 0 {
		subs, err := cleanSubtasks(*p.Subtasks)
		if err != nil {
			return err
		}
		out.Subtasks = subs
		out.FieldClocks["subtasks"] = ts
	}
	return nil
}

// ApplySyncDelete soft-deletes a todo with a tombstone when clientTS wins the deleted_at clock.
func (s *Store) ApplySyncDelete(entityID, clientTS string) (Todo, error) {
	id := strings.TrimSpace(entityID)
	if id == "" {
		return Todo{}, ErrInvalid
	}
	row, err := s.resolveSyncTarget(id)
	if err != nil {
		return Todo{}, err
	}
	if row.todo.Scope == ScopeLocal {
		return Todo{}, ErrLocalHidden
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	cur := row.todo
	cur.FieldClocks = cloneClocks(cur.FieldClocks)
	if syncpkg.CompareTS(clientTS, cur.FieldClocks["deleted_at"]) < 0 {
		return cur, nil
	}
	now := s.now()
	cur.DeletedAt = clientTS
	cur.FieldClocks["deleted_at"] = clientTS
	cur.UpdatedAt = now
	rev, err := s.nextSyncRevLocked()
	if err != nil {
		return Todo{}, err
	}
	cur.SyncRev = rev
	dismissed := cur.SourceKind != SourceManual && cur.SourceKind != SourceAI
	if err := s.upsertRowLocked(cur, dismissed); err != nil {
		return Todo{}, err
	}
	return cur, nil
}
