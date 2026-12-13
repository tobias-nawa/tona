// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package todos

import (
	"slices"
	"strings"
	"time"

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

func (s *Store) activeSortKeysLocked(excludeID string, now time.Time) ([]idSortKey, error) {
	rows, err := s.db.Query(
		`SELECT id, sort_key, source_kind, source_ref, scope FROM todos WHERE deleted_at = '' AND dismissed = 0 AND scope != ? AND sort_key != '' ORDER BY sort_key ASC, id ASC`,
		ScopeLocal,
	)
	if err != nil {
		return nil, err
	}
	type cand struct {
		item idSortKey
		row  storedRow
	}
	var cands []cand
	for rows.Next() {
		var c cand
		if err := rows.Scan(&c.item.id, &c.item.key, &c.row.todo.SourceKind, &c.row.todo.SourceRef, &c.row.todo.Scope); err != nil {
			_ = rows.Close()
			return nil, err
		}
		c.row.todo.ID = c.item.id
		if c.item.id != excludeID {
			cands = append(cands, c)
		}
	}
	rowsErr := rows.Err()
	_ = rows.Close()
	if rowsErr != nil {
		return nil, rowsErr
	}
	out := make([]idSortKey, 0, len(cands))
	for _, c := range cands {
		if !s.isVirtualRowVisibleLocked(c.row, now) {
			continue
		}
		out = append(out, c.item)
	}
	return out, nil
}

func (s *Store) resolveCreateSortKeyLocked(selfID, requested, ts string, now time.Time) (string, error) {
	active, err := s.activeSortKeysLocked(selfID, now)
	if err != nil {
		return "", err
	}
	req := strings.TrimSpace(requested)
	if req == "" {
		if len(active) == 0 {
			return syncpkg.Between("", ""), nil
		}
		if k := syncpkg.Between(active[len(active)-1].key, ""); k != "" {
			return k, nil
		}
		if err := s.rebalanceActiveSortKeysLocked(active, ts, now); err != nil {
			return "", err
		}
		k := syncpkg.Between(active[len(active)-1].key, "")
		if k == "" {
			return "", ErrInvalid
		}
		return k, nil
	}
	if !syncpkg.Valid(req) {
		return "", ErrInvalid
	}
	return s.resolveCollisionKeyLocked(req, active, ts, now)
}

func (s *Store) resolveCollisionKeyLocked(candidate string, active []idSortKey, ts string, now time.Time) (string, error) {
	collIdx := -1
	nextGreater := ""
	for i, item := range active {
		if item.key == candidate {
			collIdx = i
			continue
		}
		if item.key > candidate && (nextGreater == "" || item.key < nextGreater) {
			nextGreater = item.key
		}
	}
	if collIdx < 0 {
		return candidate, nil
	}
	if k := syncpkg.Between(candidate, nextGreater); k != "" {
		return k, nil
	}
	if err := s.rebalanceActiveSortKeysLocked(active, ts, now); err != nil {
		return "", err
	}
	nextKey := ""
	if collIdx+1 < len(active) {
		nextKey = active[collIdx+1].key
	}
	k := syncpkg.Between(active[collIdx].key, nextKey)
	if k == "" {
		return "", ErrInvalid
	}
	return k, nil
}

func (s *Store) resolveReorderSortKeyLocked(selfID string, p SyncReorderPayload, ts string, now time.Time) (string, error) {
	active, err := s.activeSortKeysLocked(selfID, now)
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
			if k, err := s.keyBetweenNeighborsLocked(active, beforeID, afterID, ts, now); err == nil {
				return k, nil
			}
		}
		return s.resolveCollisionKeyLocked(reqKey, active, ts, now)
	}
	if beforeID == "" && afterID == "" {
		return "", ErrInvalid
	}
	return s.keyBetweenNeighborsLocked(active, beforeID, afterID, ts, now)
}

func hasSortKey(active []idSortKey, key string) bool {
	for _, item := range active {
		if item.key == key {
			return true
		}
	}
	return false
}

func neighborSortBounds(active []idSortKey, beforeID, afterID string) (prevKey, nextKey, collideKey string, err error) {
	findIdx := func(id string) int {
		return slices.IndexFunc(active, func(x idSortKey) bool { return x.id == id })
	}
	switch {
	case beforeID != "" && afterID != "":
		bi, ai := findIdx(beforeID), findIdx(afterID)
		if bi < 0 || ai < 0 {
			return "", "", "", ErrNotFound
		}
		k1, k2 := active[bi].key, active[ai].key
		if k1 == k2 {
			return "", "", k1, nil
		}
		if k1 < k2 {
			return k1, k2, "", nil
		}
		return k2, k1, "", nil
	case beforeID != "":
		bi := findIdx(beforeID)
		if bi < 0 {
			return "", "", "", ErrNotFound
		}
		if bi > 0 {
			prevKey = active[bi-1].key
		}
		return prevKey, active[bi].key, "", nil
	default:
		ai := findIdx(afterID)
		if ai < 0 {
			return "", "", "", ErrNotFound
		}
		if ai+1 < len(active) {
			nextKey = active[ai+1].key
		}
		return active[ai].key, nextKey, "", nil
	}
}

func (s *Store) keyBetweenNeighborsLocked(active []idSortKey, beforeID, afterID, ts string, now time.Time) (string, error) {
	prevKey, nextKey, collideKey, err := neighborSortBounds(active, beforeID, afterID)
	if err != nil {
		return "", err
	}
	if collideKey != "" {
		return s.resolveCollisionKeyLocked(collideKey, active, ts, now)
	}
	if k := syncpkg.Between(prevKey, nextKey); k != "" {
		return s.resolveCollisionKeyLocked(k, active, ts, now)
	}
	if err := s.rebalanceActiveSortKeysLocked(active, ts, now); err != nil {
		return "", err
	}
	prevKey, nextKey, collideKey, err = neighborSortBounds(active, beforeID, afterID)
	if err != nil {
		return "", err
	}
	if collideKey != "" {
		return s.resolveCollisionKeyLocked(collideKey, active, ts, now)
	}
	k := syncpkg.Between(prevKey, nextKey)
	if k == "" {
		return "", ErrInvalid
	}
	return s.resolveCollisionKeyLocked(k, active, ts, now)
}

func (s *Store) rebalanceActiveSortKeysLocked(active []idSortKey, ts string, now time.Time) error {
	if len(active) == 0 {
		return nil
	}
	keys := syncpkg.Initial(len(active))
	if len(keys) != len(active) {
		return ErrInvalid
	}
	if ts == "" {
		ts = now.UTC().Format(syncpkg.FixedNanoLayout)
	}
	apply := func(q sqlExecer, rev int64) error {
		updatedStr := now.UTC().Format(time.RFC3339Nano)
		for i, item := range active {
			var clocksJSON string
			if err := q.QueryRow(`SELECT field_clocks_json FROM todos WHERE id = ?`, item.id).Scan(&clocksJSON); err != nil {
				return err
			}
			clocks := parseFieldClocks(clocksJSON)
			clockTS := ts
			if syncpkg.CompareTS(clocks["sort_key"], clockTS) > 0 {
				clockTS = clocks["sort_key"]
			}
			clocks["sort_key"] = clockTS
			if _, err := q.Exec(
				`UPDATE todos SET sort_key = ?, field_clocks_json = ?, sync_rev = ?, updated_at = ? WHERE id = ?`,
				keys[i], marshalFieldClocks(clocks), rev, updatedStr, item.id,
			); err != nil {
				return err
			}
		}
		return nil
	}
	if err := s.commitRebalanceTxLocked(apply); err != nil {
		return err
	}
	for i := range active {
		active[i].key = keys[i]
	}
	return nil
}

func (s *Store) commitRebalanceTxLocked(apply func(q sqlExecer, rev int64) error) error {
	if s.sync != nil {
		_, err := s.sync.CommitRev(func(rev int64) error {
			return s.withImmediateTxLocked(func(q sqlExecer) error {
				return apply(q, rev)
			})
		})
		return err
	}
	return s.withImmediateTxLocked(func(q sqlExecer) error {
		rev, err := nextSyncRevExec(q)
		if err != nil {
			return err
		}
		return apply(q, rev)
	})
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
	if row.dismissed || row.todo.DeletedAt != "" {
		return Todo{}, ErrNotFound
	}
	cur := row.todo
	cur.FieldClocks = cloneClocks(cur.FieldClocks)
	if syncpkg.CompareTS(clientTS, cur.FieldClocks["sort_key"]) < 0 {
		return cur, nil
	}
	newKey, err := s.resolveReorderSortKeyLocked(cur.ID, p, clientTS, now)
	if err != nil {
		return Todo{}, err
	}
	cur.SortKey = newKey
	cur.FieldClocks["sort_key"] = clientTS
	cur.UpdatedAt = now
	if err := s.persistTodoTxLocked(&cur, false, now); err != nil {
		return Todo{}, err
	}
	return cur, nil
}
