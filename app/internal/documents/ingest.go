// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"context"
	"fmt"
	"strings"
	"time"

	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/extract"
	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

type ingestOpts struct {
	checkVersion bool
	scope        string
	scopeOwner   string
	excludeDupID string
	locked       bool
}

type processOpts struct {
	summary      string
	excludeDupID string
	locked       bool
	// renderer renders one page of a scanned PDF at a time for the document reader; nil: only the page images the
	// parse result carries
	renderer parseclient.PDFRenderer
}

type standaloneIngestReq struct {
	origName     string
	data         []byte
	scope        string
	scopeOwner   string
	excludeDupID string
}

// Ingest stores the original untouched file in Inbox/, extracts text with page positions, proposes fields,
// runs deterministic grounding, deadline calculation, learned rules, new-version detection, and duplicate checks,
// and transitions to needs_you, filed (only if auto_file_when_sure is on and nothing is uncertain or duplicated), or failed.
func (s *Store) Ingest(ctx context.Context, origName string, data []byte, parser Parser) (Document, error) {
	return s.ingestWithOptions(ctx, origName, data, parser, ingestOpts{checkVersion: true, scope: ScopeShared})
}

func (s *Store) ingestStandaloneLocked(ctx context.Context, req standaloneIngestReq, parser Parser) (Document, error) {
	return s.ingestWithOptions(ctx, req.origName, req.data, parser, ingestOpts{
		checkVersion: false,
		scope:        req.scope,
		scopeOwner:   strings.TrimSpace(req.scopeOwner),
		excludeDupID: req.excludeDupID,
		locked:       true,
	})
}

func (s *Store) ingestWithOptions(ctx context.Context, origName string, data []byte, parser Parser, opts ingestOpts) (Document, error) {
	normScope, err := NormalizeScope(opts.scope)
	if err != nil {
		return Document{}, err
	}
	opts.scope = normScope
	if normScope != ScopeLocal {
		opts.scopeOwner = ""
	}
	cleanName, err := validateUploadInput(origName, data)
	if err != nil {
		return Document{}, err
	}
	var preParsed *parseclient.Result
	var preErr error
	if isTabularExt(cleanName) {
		doc, handled, res, err := s.ingestTabular(ctx, cleanName, data, parser, opts)
		if handled {
			return doc, err
		}
		preParsed, preErr = res, err
	}
	shaHex := sha256Hex(data)
	var prePages []parseclient.Page
	var prePageCount int
	var preMeta *extract.StructuredMeta
	var vm versionMatch
	if preErr == nil && opts.checkVersion && opts.scope != ScopeLocal {
		if preParsed != nil {
			prePages = pagesFromParseResult(preParsed)
			prePageCount = max(preParsed.PageCount, len(prePages))
		} else {
			prePages, prePageCount, preMeta, preErr = s.extractDocPages(ctx, cleanName, data, parser)
		}
		if preErr == nil {
			vm = s.detectNewVersion(ctx, cleanName, shaHex, joinPageText(prePages), prePages)
			if vm.Action == VersionActionAutoAttach {
				return s.addFileVersion(ctx, vm.TargetID, versionUpload{
					origName: cleanName, data: data, note: vm.Reason, autoAttached: true,
				}, parser)
			}
		}
	}
	return s.insertAndProcess(ctx, cleanName, data, shaHex, ingestPreState{
		pages: prePages, pageCount: prePageCount, meta: preMeta, preErr: preErr, preParsed: preParsed, match: vm, opts: opts,
	}, parser)
}

type ingestPreState struct {
	pages     []parseclient.Page
	pageCount int
	meta      *extract.StructuredMeta
	preErr    error
	preParsed *parseclient.Result
	match     versionMatch
	opts      ingestOpts
}

func (s *Store) insertAndProcess(ctx context.Context, cleanName string, data []byte, shaHex string, pre ingestPreState, parser Parser) (Document, error) {
	id := newID()
	relPath, err := s.writeUnique("Inbox", safeBaseName(cleanName), data)
	if err != nil {
		return Document{}, err
	}
	now := time.Now().UTC().Format(time.RFC3339)
	d := Document{
		ID:           id,
		State:        StateReading,
		OrigName:     cleanName,
		RelPath:      relPath,
		SHA256:       shaHex,
		SizeBytes:    int64(len(data)),
		Mime:         mimeOf(cleanName),
		Title:        firstTitle(cleanName, ""),
		DocType:      "Other",
		Tags:         []string{},
		Uncertain:    []string{},
		Scope:        pre.opts.scope,
		ScopeOwner:   pre.opts.scopeOwner,
		Version:      1,
		VersionCount: 1,
		CreatedAt:    now,
		UpdatedAt:    now,
	}
	if pre.match.Action == VersionActionPossibleVersion {
		d.VersionOf = pre.match.TargetID
		d.VersionOfTitle = pre.match.TargetTitle
		d.VersionScore = pre.match.Score
		d.VersionReason = pre.match.Reason
	}
	if err := s.insertDoc(d); err != nil {
		return Document{}, err
	}
	notifyInserted(ctx, id)
	if pre.preErr != nil {
		return s.failDoc(d, normalizeParserError(pre.preErr))
	}
	runOpts := processOpts{
		summary: "Initial read", excludeDupID: pre.opts.excludeDupID, locked: pre.opts.locked, renderer: rendererOf(parser),
	}
	if len(pre.pages) > 0 || pre.preParsed != nil {
		pages := pre.pages
		if len(pages) == 0 && pre.preParsed != nil {
			pages = pagesFromParseResult(pre.preParsed)
		}
		d.PageCount = max(pre.pageCount, len(pages))
		return s.processPages(ctx, d, data, pages, pre.meta, runOpts)
	}
	return s.process(ctx, d, data, parser, runOpts)
}

// Retry re-runs extraction and field proposal on a failed (or inbox) document.
func (s *Store) Retry(ctx context.Context, id string, parser Parser) (Document, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	data, d, err := s.FileBytes(id)
	if err != nil {
		return Document{}, err
	}
	s.PurgeThumbCache(id)
	d.State = StateReading
	d.ErrorReason = ""
	d.PageCount = 0
	d.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	if err := s.saveDoc(d); err != nil {
		return Document{}, err
	}
	return s.process(ctx, d, data, parser, processOpts{summary: "Retry read", locked: true})
}

func (s *Store) process(ctx context.Context, d Document, data []byte, parser Parser, opts processOpts) (Document, error) {
	if d.IsLocal() {
		ctx = engine.WithoutSessionID(ctx)
	}
	pages, pageCount, meta, err := s.extractDocPages(ctx, d.OrigName, data, parser)
	if err != nil {
		return s.failDoc(d, err)
	}
	if pageCount > d.PageCount {
		d.PageCount = pageCount
	}
	opts.renderer = rendererOf(parser)
	return s.processPages(ctx, d, data, pages, meta, opts)
}

func (s *Store) processPages(ctx context.Context, d Document, data []byte, pages []parseclient.Page, meta *extract.StructuredMeta, opts processOpts) (Document, error) {
	if d.IsLocal() {
		ctx = engine.WithoutSessionID(ctx)
	}
	ocrDegraded := s.runOCRStep(ctx, &d, data, pages, opts.renderer)
	if len(d.Pages) > d.PageCount {
		d.PageCount = len(d.Pages)
	}
	populatePreviewMeta(&d)
	fullText := joinPageText(d.Pages)
	d.textSimHash, _ = TextSimHash(fullText)
	s.applyExtraction(ctx, &d, fullText, meta, opts.excludeDupID)
	if ocrDegraded {
		d.Uncertain = cleanList(append(d.Uncertain, "ocr"))
	}
	items := ExtractLineItemsFromPages(d.Pages, d.Currency)
	if len(items) > 0 {
		applySumCheck(&d, CheckLineItemsSum(items, d.Amount, d.Currency))
		d.LineItems = items
	}
	if err := s.persistProcessed(&d, items, opts.summary); err != nil {
		return Document{}, err
	}
	if s.shouldAutoFile(d) {
		if opts.locked {
			return s.fileLocked(d.ID, "model")
		}
		return s.File(d.ID, "model")
	}
	return d, nil
}

func (s *Store) runOCRStep(ctx context.Context, d *Document, data []byte, pages []parseclient.Page, renderer parseclient.PDFRenderer) bool {
	pages, status, degraded := s.applyOCR(ctx, d.OrigName, data, pages, renderer)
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
	if !d.IsLocal() {
		s.indexDoc(*d)
		s.syncDeadlineReminder(*d)
	}
	if policies, err := s.RetentionPolicies(); err == nil {
		applyRetention(d, policies, time.Now().UTC())
	}
	return nil
}

func (s *Store) shouldAutoFile(d Document) bool {
	st, err := s.Settings()
	if err != nil || !st.AutoFileWhenSure {
		return false
	}
	if DocNeedsAttention(d) || !allFieldsGrounded(d.Fields) {
		return false
	}
	return d.Folder != "" || d.DocType != "Other"
}

func (s *Store) failDoc(d Document, err error) (Document, error) {
	d.State = StateFailed
	d.ErrorReason = err.Error()
	d.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	populatePreviewMeta(&d)
	if serr := s.saveDoc(d); serr != nil {
		return Document{}, serr
	}
	_ = s.recordVersion(d, "model", "Read failed: "+d.ErrorReason)
	s.gen.Add(1)
	return d, nil
}

func (s *Store) applyExtraction(ctx context.Context, d *Document, fullText string, meta *extract.StructuredMeta, excludeDupID string) {
	fullText = heuristicWindow(fullText)
	schemas, _ := s.Schemas()
	prop := proposeFields(d.OrigName, d.Pages)
	raw := heuristicRawFields(prop, fullText)
	source := "heuristic"

	d.Title, d.DocType, d.DocDate = prop.title, prop.docType, prop.docDate
	d.Sender, d.Amount, d.Currency, d.Deadline, d.Tags = prop.sender, prop.amount, prop.currency, prop.deadline, prop.tags
	applyStructuredMeta(d, raw, meta)
	d.DeadlineCalc = ""
	d.DuplicateOf, d.DuplicateKind, d.DuplicateScore = "", "", 0

	knownFolders := s.KnownFolders(40)
	st, _ := s.Settings()
	if s.Extractor != nil && strings.TrimSpace(fullText) != "" && !extract.IsArchive(d.OrigName) {
		if resp, err := s.Extractor.Extract(ctx, ExtractRequest{
			OrigName:          d.OrigName,
			Pages:             d.Pages,
			Schemas:           schemas,
			KnownSenders:      s.KnownSenders(20),
			KnownFolders:      knownFolders,
			FilingPreferences: st.FilingPreferences,
		}); err == nil {
			source = "model"
			applyModelResponse(d, resp, fullText, knownFolders, &raw)
		}
	}
	if !d.IsLocal() {
		if d.DocType == "Other" {
			if suggested := s.SuggestDocTypeForSender(firstNonEmpty(raw["sender"], d.Sender)); suggested != "" {
				d.DocType = suggested
			}
		}
		s.applyLearnedRules(d, raw, fullText)
	}
	if d.Folder == "" {
		d.Folder = proposeFolder(d.OrigName, d.DocType, firstNonEmpty(raw["sender"], raw["office"], raw["party"], d.Sender), fullText, knownFolders)
	}
	if d.Summary == "" {
		d.Summary = proposeSummary(d.DocType, d.Title, fullText)
	}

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
	finalizeUncertain(s, d, fullText, &uncert, excludeDupID)
}

func applyModelResponse(d *Document, resp ExtractResponse, fullText string, knownFolders []string, raw *map[string]string) {
	if docType := cleanExtractedValue(resp.DocType); docType != "" {
		d.DocType = docType
	}
	if title := cleanExtractedValue(resp.Title); !isGenericDocTitle(title) && usableFilingText(title) {
		d.Title = title
	} else {
		d.Title = fallbackDocTitle(d.OrigName, fullText)
	}
	if usableFilingText(resp.Folder) {
		if clean, err := SanitizeFolderPath(resp.Folder); err == nil && clean != "" && folderGrounded(clean, resp, fullText, knownFolders) {
			d.Folder = clean
		}
	}
	if usableFilingText(resp.Summary) {
		d.Summary = trimSummary(resp.Summary)
	}
	if resp.Tags != nil {
		d.Tags = filterExtractedTags(resp.Tags)
	}
	if len(resp.Fields) > 0 {
		*raw = dropForeignSenders(resp.Fields, fullText)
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

func finalizeUncertain(s *Store, d *Document, fullText string, uncert *[]string, excludeDupID string) {
	if d.DocType == "Other" {
		*uncert = append(*uncert, "doc_type")
	}
	if strings.TrimSpace(fullText) == "" {
		*uncert = append(*uncert, "title")
	}
	if d.VersionOf != "" {
		s.populateVersionOfMeta(d)
		*uncert = append(*uncert, "possible_version")
	} else if dup, ok := s.findDuplicate(d.ID, excludeDupID, d.SHA256, fullText); ok {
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
