// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"path/filepath"
	"strings"
	"time"

	"github.com/tobias-nawa/tona/app/internal/extract"
	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

// Ingest stores the original untouched file in Inbox/, extracts text with page positions, proposes fields,
// runs deterministic grounding, deadline calculation, learned rules, and duplicate checks, and transitions to
// needs_you, filed (only if auto_file_when_sure is on and nothing is uncertain or duplicated), or failed.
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
	if isTabularExt(cleanName) {
		if doc, handled, err := s.ingestTabular(cleanName, data); handled {
			return doc, err
		}
	}
	id := newID()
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
		SHA256:    sha256Hex(data),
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
	pages, meta, err := s.extractDocPages(ctx, d.OrigName, data, parser)
	if err != nil {
		return s.failDoc(d, err)
	}
	ocrDegraded := s.runOCRStep(ctx, &d, data, pages)
	fullText := joinPageText(d.Pages)
	d.textSimHash, _ = TextSimHash(fullText)
	s.applyExtraction(ctx, &d, fullText, meta)
	if ocrDegraded {
		d.Uncertain = cleanList(append(d.Uncertain, "ocr"))
	}
	items := ExtractLineItemsFromPages(d.Pages, d.Currency)
	if len(items) > 0 {
		applySumCheck(&d, CheckLineItemsSum(items, d.Amount, d.Currency))
		d.LineItems = items
	}
	if err := s.persistProcessed(&d, items, summary); err != nil {
		return Document{}, err
	}
	if s.shouldAutoFile(d) {
		return s.File(d.ID, "model")
	}
	return d, nil
}

func (s *Store) runOCRStep(ctx context.Context, d *Document, data []byte, pages []parseclient.Page) bool {
	pages, status, degraded := s.applyOCR(ctx, d.OrigName, data, pages)
	d.OCRStatus = status
	d.Pages = pages
	return degraded
}

func (s *Store) persistProcessed(d *Document, items []LineItem, summary string) error {
	d.State = StateNeedsYou
	d.ErrorReason = ""
	d.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	if err := s.saveProcessedTx(*d, items, summary); err != nil {
		return err
	}
	s.gen.Add(1)
	s.indexDoc(*d)
	s.syncDeadlineReminder(*d)
	if policies, err := s.RetentionPolicies(); err == nil {
		applyRetention(d, policies, time.Now().UTC())
	}
	return nil
}

func (s *Store) shouldAutoFile(d Document) bool {
	st, err := s.Settings()
	return err == nil && st.AutoFileWhenSure && len(d.Uncertain) == 0 &&
		d.DuplicateOf == "" && d.LineSumError == "" && allFieldsGrounded(d.Fields)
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

func (s *Store) applyExtraction(ctx context.Context, d *Document, fullText string, meta *extract.StructuredMeta) {
	schemas, _ := s.Schemas()
	prop := proposeFields(d.OrigName, d.Pages)
	raw := heuristicRawFields(prop, fullText)
	source := "heuristic"

	d.Title, d.DocType, d.DocDate = prop.title, prop.docType, prop.docDate
	d.Sender, d.Amount, d.Currency, d.Deadline, d.Tags = prop.sender, prop.amount, prop.currency, prop.deadline, prop.tags
	applyStructuredMeta(d, raw, meta)
	d.DeadlineCalc = ""
	d.DuplicateOf, d.DuplicateKind, d.DuplicateScore = "", "", 0

	if s.Extractor != nil && strings.TrimSpace(fullText) != "" && !extract.IsArchive(d.OrigName) {
		if resp, err := s.Extractor.Extract(ctx, ExtractRequest{
			OrigName: d.OrigName, Pages: d.Pages, Schemas: schemas, KnownSenders: s.KnownSenders(20),
		}); err == nil {
			source = "model"
			applyModelResponse(d, resp, fullText, &raw)
		}
	}
	if d.DocType == "Other" {
		if suggested := s.SuggestDocTypeForSender(firstNonEmpty(raw["sender"], d.Sender)); suggested != "" {
			d.DocType = suggested
		}
	}
	s.applyLearnedRules(d, raw, fullText)

	calc, hasCalc := ComputeDeadline(d.DocType, firstNonEmpty(raw["date"], raw["start_date"], d.DocDate), fullText)
	if hasCalc {
		d.DeadlineCalc = calc.Calculation
		if calc.Rule != "explicit_date" || d.Deadline == "" {
			d.Deadline = calc.Date
			setDeadlineInRaw(d.DocType, raw, calc.Date)
		}
	}
	fields, uncert := GroundFields(d.DocType, schemas, raw, d.Pages, source)
	if hasCalc && calc.Rule != "explicit_date" {
		markRuleDeadlineGrounded(fields, &uncert, calc.Rule)
	}
	d.Fields = fields
	syncTopLevelFromFields(d, fields)
	finalizeUncertain(s, d, fullText, &uncert)
}

func applyModelResponse(d *Document, resp ExtractResponse, fullText string, raw *map[string]string) {
	if resp.DocType != "" {
		d.DocType = resp.DocType
	}
	if !isGenericDocTitle(resp.Title) {
		d.Title = strings.TrimSpace(resp.Title)
	} else {
		d.Title = fallbackDocTitle(d.OrigName, fullText)
	}
	if tags := filterExtractedTags(resp.Tags); len(tags) > 0 {
		d.Tags = tags
	}
	if len(resp.Fields) > 0 {
		*raw = resp.Fields
	}
	if len(resp.Structured) > 0 {
		d.StructuredJSON = MergeStructuredJSON(d.StructuredJSON, resp.Structured)
	}
}

func setDeadlineInRaw(docType string, raw map[string]string, iso string) {
	switch strings.ToLower(docType) {
	case "tax":
		raw["objection_deadline"] = iso
	case "invoice":
		raw["due_date"] = iso
	default:
		raw["deadline"] = iso
	}
}

func markRuleDeadlineGrounded(fields []FieldValue, uncert *[]string, rule string) {
	for i := range fields {
		switch fields[i].Key {
		case "due_date", "objection_deadline", "deadline":
			fields[i].Grounded = true
			fields[i].NeedsReview = false
			fields[i].Source = "rule:" + rule
			*uncert = removeItem(*uncert, fields[i].Key)
			*uncert = removeItem(*uncert, "deadline")
		}
	}
}

func finalizeUncertain(s *Store, d *Document, fullText string, uncert *[]string) {
	if d.DocType == "Other" {
		*uncert = append(*uncert, "doc_type")
	}
	if strings.TrimSpace(fullText) == "" {
		*uncert = append(*uncert, "title")
	}
	if dup, ok := s.findDuplicate(d.ID, d.SHA256, fullText); ok {
		d.DuplicateOf = dup.DocID
		d.DuplicateKind = dup.Kind
		d.DuplicateScore = dup.Score
		*uncert = append(*uncert, "duplicate")
	}
	d.Uncertain = cleanList(*uncert)
}

func syncTopLevelFromFields(d *Document, fields []FieldValue) {
	for _, f := range fields {
		switch f.Key {
		case "sender", "office", "party":
			d.Sender = f.Value
		case "date", "start_date":
			d.DocDate = f.Value
		case "amount", "monthly_amount":
			d.Amount = sanitizeAmountValue(f.Value)
		case "currency":
			d.Currency = f.Value
		case "due_date", "objection_deadline", "deadline":
			d.Deadline = f.Value
		}
	}
	d.Amount = sanitizeAmountValue(d.Amount)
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
	if d.IsLocal() {
		_ = s.Index.RemoveDocument(d.ID)
		return
	}
	title := d.Title
	if title == "" {
		title = d.OrigName
	}
	rev := fmt.Sprintf("%d:%s", d.Version, d.UpdatedAt)
	pages := pageStringsWithMeta(d.OrigName, d.Pages, d.StructuredJSON)
	_ = s.Index.IndexDocument(d.ID, rev, title, pages)
}

// UpdateFields applies user or model edits, learns rules from user corrections, bumps version, and syncs fields/search.
func (s *Store) UpdateFields(id string, patch FieldPatch, actor string) (Document, error) {
	d, err := s.Get(id)
	if err != nil {
		return Document{}, err
	}
	prev := d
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
	if actor == "user" {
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
	prev.textSimHash = cur.textSimHash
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
