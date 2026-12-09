// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package todos

import (
	"slices"
	"strings"

	syncpkg "github.com/tobias-nawa/tona/app/internal/sync"
)

// SyncReorderPayload holds fractional sort key or neighbor IDs for todo.reorder and POST /api/todos/{id}/reorder.
type SyncReorderPayload struct {
	SortKey  string `json:"sort_key,omitempty"`
	BeforeID string `json:"before_id,omitempty"`
	AfterID  string `json:"after_id,omitempty"`
}

type idSortKey struct {
	id  string
	key string
}

func (s *Store) activeSortKeysLocked(excludeID string) ([]idSortKey, error) {
	rows, err := s.db.Query(
		`SELECT id, sort_key FROM todos WHERE deleted_at = '' AND dismissed = 0 AND scope != ? AND sort_key != '' ORDER BY sort_key ASC, id ASC`,
		ScopeLocal,
	)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []idSortKey
	for rows.Next() {
		var item idSortKey
		if err := rows.Scan(&item.id, &item.key); err != nil {
			return nil, err
		}
		if item.id != excludeID {
			out = append(out, item)
		}
	}
	return out, rows.Err()
}

func (s *Store) resolveCreateSortKeyLocked(selfID, requested string) (string, error) {
	active, err := s.activeSortKeysLocked(selfID)
	if err != nil {
		return "", err
	}
	req := strings.TrimSpace(requested)
	if req == "" {
		if len(active) == 0 {
			return syncpkg.Between("", ""), nil
		}
		return syncpkg.Between(active[len(active)-1].key, ""), nil
	}
	if !syncpkg.Valid(req) {
		return "", ErrInvalid
	}
	return resolveCollisionKey(req, active), nil
}

func resolveCollisionKey(candidate string, active []idSortKey) string {
	collides := false
	nextGreater := ""
	for _, item := range active {
		if item.key == candidate {
			collides = true
			continue
		}
		if item.key > candidate && (nextGreater == "" || item.key < nextGreater) {
			nextGreater = item.key
		}
	}
	if !collides {
		return candidate
	}
	return syncpkg.Between(candidate, nextGreater)
}

func (s *Store) resolveReorderSortKeyLocked(selfID string, p SyncReorderPayload) (string, error) {
	active, err := s.activeSortKeysLocked(selfID)
	if err != nil {
		return "", err
	}
	beforeID := strings.TrimSpace(p.BeforeID)
	afterID := strings.TrimSpace(p.AfterID)
	reqKey := strings.TrimSpace(p.SortKey)
	if reqKey != "" {
		if !syncpkg.Valid(reqKey) {
			return "", ErrInvalid
		}
		if !hasSortKey(active, reqKey) {
			return reqKey, nil
		}
		if beforeID != "" || afterID != "" {
			if k, err := keyBetweenNeighbors(active, beforeID, afterID); err == nil {
				return k, nil
			}
		}
		return resolveCollisionKey(reqKey, active), nil
	}
	if beforeID == "" && afterID == "" {
		return "", ErrInvalid
	}
	return keyBetweenNeighbors(active, beforeID, afterID)
}

func hasSortKey(active []idSortKey, key string) bool {
	for _, item := range active {
		if item.key == key {
			return true
		}
	}
	return false
}

func keyBetweenNeighbors(active []idSortKey, beforeID, afterID string) (string, error) {
	findIdx := func(id string) int {
		return slices.IndexFunc(active, func(x idSortKey) bool { return x.id == id })
	}
	var prevKey, nextKey string
	switch {
	case beforeID != "" && afterID != "":
		bi, ai := findIdx(beforeID), findIdx(afterID)
		if bi < 0 || ai < 0 {
			return "", ErrNotFound
		}
		k1, k2 := active[bi].key, active[ai].key
		if k1 == k2 {
			return resolveCollisionKey(k1, active), nil
		}
		if k1 < k2 {
			prevKey, nextKey = k1, k2
		} else {
			prevKey, nextKey = k2, k1
		}
	case beforeID != "":
		bi := findIdx(beforeID)
		if bi < 0 {
			return "", ErrNotFound
		}
		nextKey = active[bi].key
		if bi > 0 {
			prevKey = active[bi-1].key
		}
	default:
		ai := findIdx(afterID)
		if ai < 0 {
			return "", ErrNotFound
		}
		prevKey = active[ai].key
		if ai+1 < len(active) {
			nextKey = active[ai+1].key
		}
	}
	k := syncpkg.Between(prevKey, nextKey)
	if k == "" {
		return resolveCollisionKey(prevKey, active), nil
	}
	return resolveCollisionKey(k, active), nil
}

// Reorder updates a todo's fractional sort_key via direct key or before_id/after_id neighbors.
func (s *Store) Reorder(id string, p SyncReorderPayload) (Todo, error) {
	s.mu.Lock()
	ts := s.now().UTC().Format(syncpkg.FixedNanoLayout)
	s.mu.Unlock()
	return s.ApplySyncReorder(id, p, ts)
}

// ApplySyncReorder updates a todo's fractional sort_key using LWW clock comparison and collision resolution.
func (s *Store) ApplySyncReorder(entityID string, p SyncReorderPayload, clientTS string) (Todo, error) {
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
	if row.dismissed || row.todo.DeletedAt != "" {
		return Todo{}, ErrNotFound
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	cur := row.todo
	cur.FieldClocks = cloneClocks(cur.FieldClocks)
	if syncpkg.CompareTS(clientTS, cur.FieldClocks["sort_key"]) < 0 {
		return cur, nil
	}
	newKey, err := s.resolveReorderSortKeyLocked(cur.ID, p)
	if err != nil {
		return Todo{}, err
	}
	now := s.now()
	cur.SortKey = newKey
	cur.FieldClocks["sort_key"] = clientTS
	cur.UpdatedAt = now
	rev, err := s.nextSyncRevLocked()
	if err != nil {
		return Todo{}, err
	}
	cur.SyncRev = rev
	if err := s.upsertRowLocked(cur, false); err != nil {
		return Todo{}, err
	}
	return cur, nil
}
