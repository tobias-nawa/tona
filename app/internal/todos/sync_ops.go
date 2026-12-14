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
	defer s.mu.Unlock()
	now := s.now()
	row, exists, err := s.loadStoredByIDLocked(id, now)
	if err != nil {
		return Todo{}, err
	}
	if exists {
		if !s.isVirtualRowVisibleLocked(row, now) {
			return Todo{}, ErrLocalHidden
		}
		return s.mergeExistingSyncTodoLocked(row, p, clientTS, true, now)
	}
	if !ValidClientID(id) {
		return Todo{}, ErrInvalid
	}
	return s.createFromSyncPayloadLocked(id, p, clientTS, now)
}

func (s *Store) createFromSyncPayloadLocked(id string, p SyncTodoPayload, clientTS string, now time.Time) (Todo, error) {
	if p.Title == nil {
		return Todo{}, ErrInvalid
	}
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
	if err := s.checkMaxTodosLocked(); err != nil {
		return Todo{}, err
	}
	reqKey := ""
	if p.SortKey != nil {
		reqKey = *p.SortKey
	}
	sk, err := s.resolveCreateSortKeyLocked(t.ID, reqKey, clientTS, now)
	if err != nil {
		return Todo{}, err
	}
	t.SortKey = sk
	t.FieldClocks = initialFieldClocks(clientTS)
	if err := s.persistTodoTxLocked(&t, false, now); err != nil {
		return Todo{}, err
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
	s.mu.Lock()
	defer s.mu.Unlock()
	now := s.now()
	row, err := s.resolveSyncTargetLocked(id, now)
	if err != nil {
		return Todo{}, err
	}
	return s.mergeExistingSyncTodoLocked(row, p, clientTS, false, now)
}

func isVirtualTodo(t Todo) bool {
	return t.SourceKind == SourceNote || t.SourceKind == SourceDoc ||
		strings.HasPrefix(t.ID, "note:") || strings.HasPrefix(t.ID, "doc:")
}

func (s *Store) isVirtualRowVisibleLocked(row storedRow, now time.Time) bool {
	if !isVirtualTodo(row.todo) {
		return true
	}
	if row.todo.Scope == ScopeLocal {
		return false
	}
	if row.todo.SourceKind == SourceDoc || strings.HasPrefix(row.todo.ID, "doc:") {
		docID := row.todo.SourceRef
		if strings.HasPrefix(row.todo.ID, "doc:") {
			docID = strings.TrimPrefix(row.todo.ID, "doc:")
		}
		_, ok := findDocumentTodoByID(s.docs, docID, now)
		return ok
	}
	_, ok := s.findNoteTodoByID(s.notes, row.todo.ID, row.todo.SourceRef, now)
	return ok
}

// PurgeVirtualSource deletes persisted override rows for a note (including child pages) or document
// that switched to scope=local, and invalidates the virtual sync cache so the next pull emits tombstones.
func (s *Store) PurgeVirtualSource(sourceKind, sourceRef string) error {
	ref := strings.TrimSpace(sourceRef)
	if ref == "" {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	var err error
	switch sourceKind {
	case SourceDoc:
		_, err = s.db.Exec(
			`DELETE FROM todos WHERE id = ? OR (source_kind = ? AND source_ref = ?)`,
			docTodoID(ref), SourceDoc, ref,
		)
	case SourceNote:
		err = s.purgeVirtualNoteSourceLocked(strings.Trim(ref, "/"))
	default:
		return nil
	}
	if err == nil {
		s.invalidateVirtSyncLocked()
	}
	return err
}

func (s *Store) purgeVirtualNoteSourceLocked(pagePath string) error {
	if pagePath == "" {
		return nil
	}
	rows, err := s.db.Query(`SELECT id, source_ref FROM todos WHERE source_kind = ?`, SourceNote)
	if err != nil {
		return err
	}
	var ids []string
	for rows.Next() {
		var id, srcRef string
		if err := rows.Scan(&id, &srcRef); err != nil {
			_ = rows.Close()
			return err
		}
		if noteRefMatchesPath(srcRef, pagePath) {
			ids = append(ids, id)
		}
	}
	rowsErr := rows.Err()
	_ = rows.Close()
	if rowsErr != nil || len(ids) == 0 {
		return rowsErr
	}
	return s.withImmediateTxLocked(func(q sqlExecer) error {
		for _, id := range ids {
			if _, err := q.Exec(`DELETE FROM todos WHERE id = ?`, id); err != nil {
				return err
			}
		}
		return nil
	})
}

func noteRefMatchesPath(sourceRef, targetPath string) bool {
	pagePath, _, ok := parseNoteRef(sourceRef)
	if !ok {
		return false
	}
	pLow := strings.ToLower(strings.Trim(pagePath, "/"))
	tLow := strings.ToLower(strings.Trim(targetPath, "/"))
	return pLow == tLow || strings.HasPrefix(pLow, tLow+"/")
}

func (s *Store) resolveSyncTargetLocked(id string, now time.Time) (storedRow, error) {
	row, exists, err := s.loadStoredByIDLocked(id, now)
	if err != nil {
		return storedRow{}, err
	}
	if exists {
		if !s.isVirtualRowVisibleLocked(row, now) {
			return storedRow{}, ErrLocalHidden
		}
		return row, nil
	}
	virt, err := s.getByIDLocked(id, now)
	if err != nil {
		return storedRow{}, err
	}
	return storedRow{todo: virt}, nil
}

func (s *Store) mergeExistingSyncTodoLocked(row storedRow, p SyncTodoPayload, clientTS string, allowRevive bool, now time.Time) (Todo, error) {
	if row.todo.Scope == ScopeLocal {
		return Todo{}, ErrLocalHidden
	}
	merged, titleChanged, err := applyLWWPayload(row.todo, p, clientTS, now)
	if err != nil {
		return Todo{}, err
	}
	dismissed := row.dismissed
	reviving := allowRevive && (row.todo.DeletedAt != "" || row.dismissed) &&
		syncpkg.CompareTS(clientTS, merged.FieldClocks["deleted_at"]) >= 0
	if reviving {
		if err := s.checkMaxTodosLocked(); err != nil {
			return Todo{}, err
		}
		merged.DeletedAt = ""
		dismissed = false
		merged.FieldClocks["deleted_at"] = clientTS
	}
	if row.todo.SourceKind == SourceNote && (merged.Done != row.todo.Done || titleChanged) {
		var newTitle *string
		if titleChanged {
			newTitle = &merged.Title
		}
		if err := syncNoteCheckbox(s.notes, row.todo.SourceRef, row.todo.Title, merged.Done, newTitle); err != nil {
			return Todo{}, err
		}
	}
	return s.persistSyncMergedLocked(merged, p.SortKey, clientTS, dismissed, now)
}

func (s *Store) persistSyncMergedLocked(merged Todo, reqSortKey *string, clientTS string, dismissed bool, now time.Time) (Todo, error) {
	if reqSortKey != nil && syncpkg.CompareTS(clientTS, merged.FieldClocks["sort_key"]) >= 0 {
		sk, err := s.resolveCreateSortKeyLocked(merged.ID, *reqSortKey, clientTS, now)
		if err != nil {
			return Todo{}, err
		}
		merged.SortKey = sk
		merged.FieldClocks["sort_key"] = clientTS
	} else if merged.SortKey == "" {
		sk, err := s.resolveCreateSortKeyLocked(merged.ID, "", clientTS, now)
		if err != nil {
			return Todo{}, err
		}
		merged.SortKey = sk
	}
	merged.UpdatedAt = now
	if err := s.persistTodoTxLocked(&merged, dismissed, now); err != nil {
		return Todo{}, err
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
	s.mu.Lock()
	defer s.mu.Unlock()
	now := s.now()
	row, err := s.resolveSyncTargetLocked(id, now)
	if err != nil {
		return Todo{}, err
	}
	if row.todo.Scope == ScopeLocal {
		return Todo{}, ErrLocalHidden
	}
	cur := row.todo
	cur.FieldClocks = cloneClocks(cur.FieldClocks)
	if syncpkg.CompareTS(clientTS, cur.FieldClocks["deleted_at"]) < 0 {
		return cur, nil
	}
	cur.DeletedAt = clientTS
	cur.FieldClocks["deleted_at"] = clientTS
	cur.UpdatedAt = now
	dismissed := cur.SourceKind != SourceManual && cur.SourceKind != SourceAI
	if err := s.persistTodoTxLocked(&cur, dismissed, now); err != nil {
		return Todo{}, err
	}
	if dismissed {
		s.invalidateVirtSyncLocked()
	}
	return cur, nil
}
