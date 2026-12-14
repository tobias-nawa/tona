// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"encoding/json"
	"errors"
	"path"
	"strings"
	"time"
)

// UpdateFields applies user or model edits, moves the file on disk when folder changes, learns rules, bumps version, and syncs search.
func (s *Store) UpdateFields(id string, patch FieldPatch, actor string) (Document, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	d, err := s.Get(id)
	if err != nil {
		return Document{}, err
	}
	prev := d
	if actor == "" {
		actor = "user"
	}
	if err := applyPatch(&d, patch); err != nil {
		return Document{}, err
	}
	s.syncPatchedFields(&d, patch, actor)
	summary := "Edited fields"
	if patch.Folder != nil && d.Folder != prev.Folder && d.State != StateFailed {
		if err := s.relocateToFolder(&d); err != nil {
			return Document{}, err
		}
		summary = "Moved to " + d.Folder
	}
	d.Version++
	d.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	if err := s.saveDoc(d); err != nil {
		return Document{}, err
	}
	if err := s.saveFields(d.ID, d.DocType, d.Sender, d.Fields); err != nil {
		return Document{}, err
	}
	if err := s.recordVersion(d, actor, summary); err != nil {
		return Document{}, err
	}
	if actor == "user" && !d.IsLocal() {
		s.learnRuleFromCorrection(prev, d)
	}
	s.gen.Add(1)
	s.indexDoc(d)
	s.syncDeadlineReminder(d)
	if policies, err := s.RetentionPolicies(); err == nil {
		applyRetention(&d, policies, time.Now().UTC())
	}
	return d, nil
}

func (s *Store) syncPatchedFields(d *Document, patch FieldPatch, actor string) {
	schemas, _ := s.Schemas()
	raw := map[string]string{}
	for _, f := range d.Fields {
		raw[f.Key] = f.Value
	}
	for k, v := range patch.Fields {
		raw[k] = strings.TrimSpace(v)
	}
	applyTopLevelToRaw(d, raw)
	fields, _ := GroundFields(d.DocType, schemas, raw, d.Pages, actor)
	if actor == "user" {
		for i := range fields {
			fields[i].NeedsReview = false
		}
	}
	d.Fields = fields
	syncTopLevelFromFields(d, fields)
}

func applyTopLevelToRaw(d *Document, raw map[string]string) {
	switch strings.ToLower(d.DocType) {
	case "tax":
		raw["office"], raw["amount"], raw["currency"], raw["objection_deadline"] = d.Sender, d.Amount, d.Currency, d.Deadline
	case "contract":
		raw["party"], raw["start_date"], raw["monthly_amount"], raw["currency"] = d.Sender, d.DocDate, d.Amount, d.Currency
	default:
		raw["sender"], raw["date"], raw["amount"], raw["currency"] = d.Sender, d.DocDate, d.Amount, d.Currency
		raw["due_date"], raw["deadline"] = d.Deadline, d.Deadline
	}
}

// File moves the original file untouched into its folder (or <Type>/<Year>/) and marks the document filed.
func (s *Store) File(id, actor string) (Document, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.fileLocked(id, actor)
}

func (s *Store) fileLocked(id, actor string) (Document, error) {
	d, err := s.Get(id)
	if err != nil {
		return Document{}, err
	}
	if actor == "" {
		actor = "user"
	}
	targetRel := s.filedRelPath(d)
	if targetRel != d.RelPath {
		oldDir := path.Dir(strings.ReplaceAll(d.RelPath, "\\", "/"))
		movedRel, err := s.moveFile(d.RelPath, targetRel)
		if err != nil {
			return Document{}, err
		}
		d.RelPath = movedRel
		s.removeEmptyParentsRel(oldDir)
	}
	d.State = StateFiled
	d.ErrorReason = ""
	d.Uncertain = []string{}
	for i := range d.Fields {
		d.Fields[i].NeedsReview = false
	}
	d.Version++
	d.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	if err := s.saveDoc(d); err != nil {
		return Document{}, err
	}
	if err := s.saveFields(d.ID, d.DocType, d.Sender, d.Fields); err != nil {
		return Document{}, err
	}
	if err := s.recordVersion(d, actor, "Filed to "+d.RelPath); err != nil {
		return Document{}, err
	}
	s.gen.Add(1)
	return d, nil
}

// Undo restores the previous version snapshot (including moving the file back if undoing a filing or move action).
func (s *Store) Undo(id string) (Document, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	cur, err := s.Get(id)
	if err != nil {
		return Document{}, err
	}
	rows, err := s.db.Query(`SELECT version, snapshot_json FROM document_versions WHERE doc_id = ? ORDER BY version DESC LIMIT 2`, id)
	if err != nil {
		return Document{}, err
	}
	defer rows.Close()
	var snaps []string
	for rows.Next() {
		var ver int
		var snap string
		if err := rows.Scan(&ver, &snap); err != nil {
			return Document{}, err
		}
		snaps = append(snaps, snap)
	}
	if len(snaps) < 2 {
		return Document{}, errors.New("nothing to undo")
	}
	var prev Document
	if err := json.Unmarshal([]byte(snaps[1]), &prev); err != nil {
		return Document{}, err
	}
	prev.Pages = cur.Pages
	prev.PageCount = cur.PageCount
	prev.OrigName = cur.OrigName
	prev.SHA256 = cur.SHA256
	prev.SizeBytes = cur.SizeBytes
	prev.Mime = cur.Mime
	prev.VersionCount = cur.VersionCount
	prev.VersionNote = cur.VersionNote
	prev.AutoAttachedVersion = cur.AutoAttachedVersion
	prev.textSimHash = cur.textSimHash
	prev.Scope = cur.Scope
	prev.ScopeOwner = cur.ScopeOwner
	populatePreviewMeta(&prev)
	if prev.RelPath != cur.RelPath {
		oldDir := path.Dir(strings.ReplaceAll(cur.RelPath, "\\", "/"))
		movedRel, err := s.moveFile(cur.RelPath, prev.RelPath)
		if err != nil {
			return Document{}, err
		}
		prev.RelPath = movedRel
		s.removeEmptyParentsRel(oldDir)
	}
	prev.Version = cur.Version + 1
	prev.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	if err := s.saveDoc(prev); err != nil {
		return Document{}, err
	}
	if err := s.saveFields(prev.ID, prev.DocType, prev.Sender, prev.Fields); err != nil {
		return Document{}, err
	}
	if err := s.recordVersion(prev, "user", "Undid last change"); err != nil {
		return Document{}, err
	}
	s.gen.Add(1)
	s.indexDoc(prev)
	s.syncDeadlineReminder(prev)
	return prev, nil
}
