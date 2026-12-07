// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"context"
	"crypto/sha256"
	"database/sql"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"path/filepath"
	"strings"
	"time"

	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

// Ingest stores the original untouched file in Inbox/, extracts text with page positions, proposes fields, and
// transitions to needs_you, filed (only if auto_file_when_sure is on and nothing is uncertain), or failed.
func (s *Store) Ingest(ctx context.Context, origName string, data []byte, parser Parser) (Document, error) {
	cleanName := filepath.Base(strings.TrimSpace(origName))
	if cleanName == "" || cleanName == "." || cleanName == string(filepath.Separator) {
		return Document{}, errors.New("filename is required")
	}
	if len(data) == 0 {
		return Document{}, errors.New("file is empty")
	}
	if len(data) > MaxFileBytes {
		return Document{}, fmt.Errorf("file is larger than %d MiB", MaxFileBytes>>20)
	}
	id := newID()
	sum := sha256.Sum256(data)
	relPath, err := s.writeUnique("Inbox", safeBaseName(cleanName), data)
	if err != nil {
		return Document{}, err
	}
	now := time.Now().UTC().Format(time.RFC3339)
	d := Document{
		ID:        id,
		State:     StateReading,
		OrigName:  cleanName,
		RelPath:   relPath,
		SHA256:    hex.EncodeToString(sum[:]),
		SizeBytes: int64(len(data)),
		Mime:      mimeOf(cleanName),
		Title:     firstTitle(cleanName, ""),
		DocType:   "Other",
		Tags:      []string{},
		Uncertain: []string{},
		Version:   1,
		CreatedAt: now,
		UpdatedAt: now,
	}
	if err := s.insertDoc(d); err != nil {
		return Document{}, err
	}
	return s.process(ctx, d, data, parser, "Initial read")
}

// Retry re-runs extraction and field proposal on a failed (or inbox) document.
func (s *Store) Retry(ctx context.Context, id string, parser Parser) (Document, error) {
	data, d, err := s.FileBytes(id)
	if err != nil {
		return Document{}, err
	}
	d.State = StateReading
	d.ErrorReason = ""
	d.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	if err := s.saveDoc(d); err != nil {
		return Document{}, err
	}
	return s.process(ctx, d, data, parser, "Retry read")
}

func (s *Store) process(ctx context.Context, d Document, data []byte, parser Parser, summary string) (Document, error) {
	pages, err := extractPages(ctx, d.OrigName, data, parser)
	if err != nil {
		return s.failDoc(d, err)
	}
	d.Pages = pages
	s.applyExtraction(ctx, &d)
	d.State = StateNeedsYou
	d.ErrorReason = ""
	d.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	if err := s.saveDoc(d); err != nil {
		return Document{}, err
	}
	if err := s.saveFields(d.ID, d.DocType, d.Sender, d.Fields); err != nil {
		return Document{}, err
	}
	if err := s.recordVersion(d, "model", summary); err != nil {
		return Document{}, err
	}
	s.gen.Add(1)
	s.indexDoc(d)
	st, err := s.Settings()
	if err == nil && st.AutoFileWhenSure && len(d.Uncertain) == 0 && allFieldsGrounded(d.Fields) {
		return s.File(d.ID, "model")
	}
	return d, nil
}

func (s *Store) failDoc(d Document, err error) (Document, error) {
	d.State = StateFailed
	d.ErrorReason = err.Error()
	d.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	if serr := s.saveDoc(d); serr != nil {
		return Document{}, serr
	}
	_ = s.recordVersion(d, "model", "Read failed: "+d.ErrorReason)
	s.gen.Add(1)
	return d, nil
}

func (s *Store) applyExtraction(ctx context.Context, d *Document) {
	schemas, _ := s.Schemas()
	prop := proposeFields(d.OrigName, d.Pages)
	raw := heuristicRawFields(prop, joinPageText(d.Pages))
	source := "heuristic"

	d.Title = prop.title
	d.DocType = prop.docType
	d.DocDate = prop.docDate
	d.Sender = prop.sender
	d.Amount = prop.amount
	d.Currency = prop.currency
	d.Deadline = prop.deadline
	d.Tags = prop.tags

	if s.Extractor != nil && strings.TrimSpace(joinPageText(d.Pages)) != "" {
		resp, err := s.Extractor.Extract(ctx, ExtractRequest{
			OrigName:     d.OrigName,
			Pages:        d.Pages,
			Schemas:      schemas,
			KnownSenders: s.KnownSenders(20),
		})
		if err == nil {
			source = "model"
			if resp.DocType != "" {
				d.DocType = resp.DocType
			}
			if resp.Title != "" {
				d.Title = resp.Title
			}
			if len(resp.Tags) > 0 {
				d.Tags = resp.Tags
			}
			if len(resp.Fields) > 0 {
				raw = resp.Fields
			}
		}
	}
	if d.DocType == "Other" {
		if suggested := s.SuggestDocTypeForSender(firstNonEmpty(raw["sender"], d.Sender)); suggested != "" {
			d.DocType = suggested
		}
	}
	fields, uncert := GroundFields(d.DocType, schemas, raw, d.Pages, source)
	d.Fields = fields
	syncTopLevelFromFields(d, fields)
	if d.DocType == "Other" {
		uncert = append(uncert, "doc_type")
	}
	if strings.TrimSpace(joinPageText(d.Pages)) == "" {
		uncert = append(uncert, "title")
	}
	d.Uncertain = cleanList(uncert)
}

func syncTopLevelFromFields(d *Document, fields []FieldValue) {
	for _, f := range fields {
		switch f.Key {
		case "sender", "office", "party":
			d.Sender = f.Value
		case "date", "start_date":
			d.DocDate = f.Value
		case "amount", "monthly_amount":
			d.Amount = f.Value
		case "currency":
			d.Currency = f.Value
		case "due_date", "objection_deadline", "deadline":
			d.Deadline = f.Value
		}
	}
}

func allFieldsGrounded(fields []FieldValue) bool {
	for _, f := range fields {
		if !f.Grounded || f.NeedsReview {
			return false
		}
	}
	return true
}

func joinPageText(pages []parseclient.Page) string {
	var sb strings.Builder
	for _, p := range pages {
		sb.WriteString(p.Text)
		sb.WriteByte('\n')
	}
	return sb.String()
}

func firstNonEmpty(vals ...string) string {
	for _, v := range vals {
		if strings.TrimSpace(v) != "" {
			return strings.TrimSpace(v)
		}
	}
	return ""
}

func (s *Store) indexDoc(d Document) {
	if s.Index == nil {
		return
	}
	title := d.Title
	if title == "" {
		title = d.OrigName
	}
	rev := fmt.Sprintf("%d:%s", d.Version, d.UpdatedAt)
	_ = s.Index.IndexDocument(d.ID, rev, title, pageStrings(d.Pages))
}

// UpdateFields applies user or model edits, bumps the version, syncs document_fields and search, and records undo.
func (s *Store) UpdateFields(id string, patch FieldPatch, actor string) (Document, error) {
	d, err := s.Get(id)
	if err != nil {
		return Document{}, err
	}
	if actor == "" {
		actor = "user"
	}
	applyPatch(&d, patch)
	s.syncPatchedFields(&d, patch, actor)
	d.Version++
	d.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	if err := s.saveDoc(d); err != nil {
		return Document{}, err
	}
	if err := s.saveFields(d.ID, d.DocType, d.Sender, d.Fields); err != nil {
		return Document{}, err
	}
	if err := s.recordVersion(d, actor, "Edited fields"); err != nil {
		return Document{}, err
	}
	s.gen.Add(1)
	s.indexDoc(d)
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
		raw["office"] = d.Sender
		raw["amount"] = d.Amount
		raw["currency"] = d.Currency
		raw["objection_deadline"] = d.Deadline
	case "contract":
		raw["party"] = d.Sender
		raw["start_date"] = d.DocDate
		raw["monthly_amount"] = d.Amount
		raw["currency"] = d.Currency
	default:
		raw["sender"] = d.Sender
		raw["date"] = d.DocDate
		raw["amount"] = d.Amount
		raw["currency"] = d.Currency
		raw["due_date"] = d.Deadline
		raw["deadline"] = d.Deadline
	}
}

// File moves the original file untouched into <Type>/<Year>/<readable-name>.<ext> and marks the document filed.
func (s *Store) File(id, actor string) (Document, error) {
	d, err := s.Get(id)
	if err != nil {
		return Document{}, err
	}
	if actor == "" {
		actor = "user"
	}
	targetRel := s.filedRelPath(d)
	if targetRel != d.RelPath {
		movedRel, err := s.moveFile(d.RelPath, targetRel)
		if err != nil {
			return Document{}, err
		}
		d.RelPath = movedRel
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

// Undo restores the previous version snapshot (including moving the file back if undoing a filing action).
func (s *Store) Undo(id string) (Document, error) {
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
	if prev.RelPath != cur.RelPath {
		movedRel, err := s.moveFile(cur.RelPath, prev.RelPath)
		if err != nil {
			return Document{}, err
		}
		prev.RelPath = movedRel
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
	return prev, nil
}

func applyPatch(d *Document, p FieldPatch) {
	if p.Title != nil {
		d.Title = strings.TrimSpace(*p.Title)
	}
	if p.Sender != nil {
		d.Sender = strings.TrimSpace(*p.Sender)
	}
	if p.DocType != nil && strings.TrimSpace(*p.DocType) != "" {
		d.DocType = strings.TrimSpace(*p.DocType)
	}
	if p.DocDate != nil {
		d.DocDate = strings.TrimSpace(*p.DocDate)
	}
	if p.Amount != nil {
		d.Amount = strings.TrimSpace(*p.Amount)
	}
	if p.Currency != nil {
		d.Currency = strings.TrimSpace(*p.Currency)
	}
	if p.Deadline != nil {
		d.Deadline = strings.TrimSpace(*p.Deadline)
	}
	if p.HasTags {
		d.Tags = cleanList(p.Tags)
	}
	if p.HasUncert {
		d.Uncertain = cleanList(p.Uncertain)
	}
}

func extractPages(ctx context.Context, origName string, data []byte, parser Parser) ([]parseclient.Page, error) {
	ext := strings.ToLower(filepath.Ext(origName))
	switch ext {
	case ".txt", ".md":
		return parseclient.PagesFromPlainText(string(data)), nil
	case ".png", ".jpg", ".jpeg", ".webp":
		// Scans/photos wait for the local OCR model (#275); keep as an inspectable single page for manual tagging.
		return []parseclient.Page{{N: 1, Text: ""}}, nil
	}
	kind, ok := parseclient.KindOf(origName)
	if !ok {
		return nil, fmt.Errorf("unsupported file type %q", ext)
	}
	if parser == nil {
		if ext == ".csv" || ext == ".tsv" {
			return parseclient.PagesFromPlainText(string(data)), nil
		}
		return nil, errors.New("document reader (tona-parse) is not available")
	}
	res, err := parser.Parse(ctx, kind, data)
	if err != nil {
		return nil, err
	}
	if len(res.Pages) > 0 {
		return res.Pages, nil
	}
	return parseclient.PagesFromPlainText(res.Markdown()), nil
}

func (s *Store) insertDoc(d Document) error {
	tags, uncert, pages := marshalMeta(d)
	_, err := s.db.Exec(`INSERT INTO documents(
		id, state, error_reason, orig_name, rel_path, sha256, size_bytes, mime,
		title, sender, doc_type, doc_date, amount, currency, deadline,
		tags_json, uncertain_json, pages_json, version, created_at, updated_at
	) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)`,
		d.ID, d.State, d.ErrorReason, d.OrigName, d.RelPath, d.SHA256, d.SizeBytes, d.Mime,
		d.Title, d.Sender, d.DocType, d.DocDate, d.Amount, d.Currency, d.Deadline,
		tags, uncert, pages, d.Version, d.CreatedAt, d.UpdatedAt)
	return err
}

func (s *Store) saveDoc(d Document) error {
	tags, uncert, pages := marshalMeta(d)
	res, err := s.db.Exec(`UPDATE documents SET
		state=?, error_reason=?, rel_path=?, title=?, sender=?, doc_type=?, doc_date=?,
		amount=?, currency=?, deadline=?, tags_json=?, uncertain_json=?, pages_json=?,
		version=?, updated_at=? WHERE id=?`,
		d.State, d.ErrorReason, d.RelPath, d.Title, d.Sender, d.DocType, d.DocDate,
		d.Amount, d.Currency, d.Deadline, tags, uncert, pages, d.Version, d.UpdatedAt, d.ID)
	if err != nil {
		return err
	}
	if n, _ := res.RowsAffected(); n == 0 {
		return sql.ErrNoRows
	}
	return nil
}

func (s *Store) recordVersion(d Document, actor, summary string) error {
	copyDoc := d
	copyDoc.Pages = nil // pages live in documents; snapshots stay small and fast
	raw, err := json.Marshal(copyDoc)
	if err != nil {
		return err
	}
	_, err = s.db.Exec(`INSERT INTO document_versions(doc_id, version, actor, summary, snapshot_json, created_at)
		VALUES(?,?,?,?,?,?)`, d.ID, d.Version, actor, summary, string(raw), d.UpdatedAt)
	return err
}
