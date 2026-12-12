// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"crypto/rand"
	"database/sql"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"path"
	"strings"
	"time"
)

type appliedReorgMove struct {
	DocID       string `json:"doc_id"`
	PrevFolder  string `json:"prev_folder"`
	PrevRelPath string `json:"prev_rel_path"`
	PrevState   string `json:"prev_state"`
	NewFolder   string `json:"new_folder"`
	NewRelPath  string `json:"new_rel_path"`
}

type validatedMove struct {
	doc    Document
	target string
}

// ApplyReorganize validates every move, relocates files on disk atomically with version snapshots, and records one batch.
func (s *Store) ApplyReorganize(moves []ReorgMove, preferences string) (ReorgApplyResult, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	validated, err := s.validateReorgMoves(moves)
	if err != nil {
		return ReorgApplyResult{}, err
	}
	curSettings, err := s.Settings()
	if err != nil {
		return ReorgApplyResult{}, err
	}
	applied, err := s.executeReorgMoves(validated)
	if err != nil {
		return ReorgApplyResult{}, err
	}
	batchID := newBatchID()
	now := time.Now().UTC().Format(time.RFC3339)
	rawMoves, _ := json.Marshal(applied)
	newPref := strings.TrimSpace(preferences)
	if newPref == "" {
		newPref = curSettings.FilingPreferences
	}
	if _, err := s.db.Exec(
		`INSERT INTO document_reorg_batches(id, preferences, prev_preferences, moves_json, created_at, undone_at)
		VALUES(?,?,?,?,?,?)`,
		batchID, newPref, curSettings.FilingPreferences, string(rawMoves), now, "",
	); err != nil {
		s.rollbackAppliedMoves(applied)
		return ReorgApplyResult{}, err
	}
	if newPref != curSettings.FilingPreferences {
		curSettings.FilingPreferences = newPref
		_, _ = s.UpdateSettings(curSettings)
	}
	s.gen.Add(1)
	return ReorgApplyResult{BatchID: batchID, MovedCount: len(applied)}, nil
}

func (s *Store) validateReorgMoves(moves []ReorgMove) ([]validatedMove, error) {
	seen := map[string]bool{}
	out := make([]validatedMove, 0, len(moves))
	for _, m := range moves {
		if seen[m.DocID] {
			continue
		}
		seen[m.DocID] = true
		clean, err := SanitizeFolderPath(m.To)
		if err != nil || clean == "" {
			return nil, fmt.Errorf("invalid target folder %q", m.To)
		}
		d, err := s.Get(m.DocID)
		if err != nil {
			return nil, err
		}
		if d.IsLocal() {
			return nil, fmt.Errorf("cannot reorganize local-only document %s", d.ID)
		}
		if d.Folder == clean {
			continue
		}
		out = append(out, validatedMove{doc: d, target: clean})
	}
	return out, nil
}

func (s *Store) executeReorgMoves(validated []validatedMove) ([]appliedReorgMove, error) {
	applied := make([]appliedReorgMove, 0, len(validated))
	for _, vm := range validated {
		d := vm.doc
		rec := appliedReorgMove{
			DocID:       d.ID,
			PrevFolder:  d.Folder,
			PrevRelPath: d.RelPath,
			PrevState:   d.State,
			NewFolder:   vm.target,
		}
		d.Folder = vm.target
		if d.State != StateFailed {
			if err := s.relocateToFolder(&d); err != nil {
				s.rollbackAppliedMoves(applied)
				return nil, err
			}
		}
		rec.NewRelPath = d.RelPath
		d.Version++
		d.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
		if err := s.saveDoc(d); err != nil {
			s.rollbackRelocatedFile(d.RelPath, rec.PrevRelPath)
			s.rollbackAppliedMoves(applied)
			return nil, err
		}
		_ = s.recordVersion(d, "user", "Reorganized to "+d.Folder)
		applied = append(applied, rec)
	}
	return applied, nil
}

func (s *Store) rollbackRelocatedFile(curRel, prevRel string) {
	if curRel == prevRel || prevRel == "" {
		return
	}
	oldDir := path.Dir(strings.ReplaceAll(curRel, "\\", "/"))
	if _, err := s.moveFile(curRel, prevRel); err == nil {
		s.removeEmptyParentsRel(oldDir)
	}
}

func (s *Store) rollbackAppliedMoves(applied []appliedReorgMove) {
	for i := len(applied) - 1; i >= 0; i-- {
		rec := applied[i]
		d, err := s.Get(rec.DocID)
		if err != nil {
			continue
		}
		if rec.NewRelPath != rec.PrevRelPath {
			oldDir := path.Dir(strings.ReplaceAll(d.RelPath, "\\", "/"))
			if moved, err := s.moveFile(d.RelPath, rec.PrevRelPath); err == nil {
				d.RelPath = moved
				s.removeEmptyParentsRel(oldDir)
			}
		}
		d.Folder = rec.PrevFolder
		d.State = rec.PrevState
		_ = s.saveDoc(d)
	}
}

// UndoReorganize reverts an entire reorganization batch atomically, restoring folders, files, and preferences.
func (s *Store) UndoReorganize(batchID string) (ReorgApplyResult, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	id, prevPref, movesJSON, err := s.loadReorgBatch(batchID)
	if err != nil {
		return ReorgApplyResult{}, err
	}
	var applied []appliedReorgMove
	if err := json.Unmarshal([]byte(movesJSON), &applied); err != nil {
		return ReorgApplyResult{}, err
	}
	reverted := 0
	for i := len(applied) - 1; i >= 0; i-- {
		rec := applied[i]
		d, err := s.Get(rec.DocID)
		if err != nil {
			continue
		}
		if d.RelPath != rec.PrevRelPath && rec.PrevRelPath != "" {
			oldDir := path.Dir(strings.ReplaceAll(d.RelPath, "\\", "/"))
			if moved, err := s.moveFile(d.RelPath, rec.PrevRelPath); err == nil {
				d.RelPath = moved
				s.removeEmptyParentsRel(oldDir)
			}
		}
		d.Folder = rec.PrevFolder
		d.State = rec.PrevState
		d.Version++
		d.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
		if err := s.saveDoc(d); err != nil {
			return ReorgApplyResult{}, err
		}
		_ = s.recordVersion(d, "user", "Undid reorganization")
		reverted++
	}
	now := time.Now().UTC().Format(time.RFC3339)
	if _, err := s.db.Exec(`UPDATE document_reorg_batches SET undone_at = ? WHERE id = ?`, now, id); err != nil {
		return ReorgApplyResult{}, err
	}
	if st, err := s.Settings(); err == nil {
		st.FilingPreferences = prevPref
		_, _ = s.UpdateSettings(st)
	}
	s.gen.Add(1)
	return ReorgApplyResult{BatchID: id, MovedCount: reverted}, nil
}

func (s *Store) loadReorgBatch(batchID string) (string, string, string, error) {
	var id, prevPref, movesJSON, undoneAt string
	var err error
	if strings.TrimSpace(batchID) != "" {
		err = s.db.QueryRow(
			`SELECT id, prev_preferences, moves_json, undone_at FROM document_reorg_batches WHERE id = ?`,
			strings.TrimSpace(batchID),
		).Scan(&id, &prevPref, &movesJSON, &undoneAt)
	} else {
		err = s.db.QueryRow(
			`SELECT id, prev_preferences, moves_json, undone_at FROM document_reorg_batches WHERE undone_at = '' ORDER BY created_at DESC LIMIT 1`,
		).Scan(&id, &prevPref, &movesJSON, &undoneAt)
	}
	if errors.Is(err, sql.ErrNoRows) {
		return "", "", "", ErrNotFound
	}
	if err != nil {
		return "", "", "", err
	}
	if undoneAt != "" {
		return "", "", "", errors.New("reorganization batch was already undone")
	}
	return id, prevPref, movesJSON, nil
}

func newBatchID() string {
	var b [6]byte
	_, _ = rand.Read(b[:])
	return "reorg_" + hex.EncodeToString(b[:])
}
