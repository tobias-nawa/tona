// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path"
	"path/filepath"
	"strings"
	"time"

	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

// ErrVersionNotFound is returned when a requested file version number does not exist on a document.
var ErrVersionNotFound = errors.New("document version not found")

// Version resolution actions for uncertain "Possible new version" matches (#659).
const (
	VersionResolveAttach       = "attach"
	VersionResolveKeepSeparate = "keep_separate"
)

// FileVersion describes one immutable file revision (1-based) of a document.
type FileVersion struct {
	ID            int64              `json:"id"`
	DocumentID    string             `json:"document_id"`
	VersionNum    int                `json:"version_num"`
	IsCurrent     bool               `json:"is_current"`
	StoredRelPath string             `json:"stored_rel_path,omitempty"`
	OrigName      string             `json:"orig_name"`
	FileExt       string             `json:"file_ext,omitempty"`
	SHA256        string             `json:"sha256"`
	SizeBytes     int64              `json:"size_bytes"`
	PageCount     int                `json:"page_count"`
	HasPreview    bool               `json:"has_preview"`
	Note          string             `json:"note,omitempty"`
	ExtractedText string             `json:"extracted_text,omitempty"`
	Pages         []parseclient.Page `json:"pages,omitempty"`
	Summary       string             `json:"summary,omitempty"`
	AutoAttached  bool               `json:"auto_attached,omitempty"`
	CreatedAt     string             `json:"created_at"`
}

// SplitResult holds both the detached standalone document and the updated original document after a split.
type SplitResult struct {
	Document Document `json:"document"`
	Parent   Document `json:"parent"`
}

// ListFileVersions returns all file versions of a document, newest first, including the active version.
func (s *Store) ListFileVersions(id string) ([]FileVersion, error) {
	d, err := s.Get(id)
	if err != nil {
		return nil, err
	}
	cur := currentFileVersion(d)
	out := []FileVersion{cur}
	rows, err := s.db.Query(`SELECT id, document_id, version_num, stored_rel_path, orig_name, sha256, size_bytes,
		page_count, note, extracted_text, pages_json, summary, created_at
		FROM document_file_versions WHERE document_id = ? ORDER BY version_num DESC`, id)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	for rows.Next() {
		fv, err := scanFileVersion(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, fv)
	}
	return out, rows.Err()
}

type versionUpload struct {
	origName     string
	data         []byte
	note         string
	autoAttached bool
}

// AddFileVersion archives the current file untouched under .tona/versions/<doc_id>/ and activates the new file as v<N+1>.
func (s *Store) AddFileVersion(ctx context.Context, id, origName string, data []byte, note string, parser Parser) (Document, error) {
	return s.addFileVersion(ctx, id, versionUpload{origName: origName, data: data, note: note}, parser)
}

func (s *Store) addFileVersion(ctx context.Context, id string, up versionUpload, parser Parser) (Document, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.addFileVersionLocked(ctx, id, up, parser)
}

func (s *Store) addFileVersionLocked(ctx context.Context, id string, up versionUpload, parser Parser) (Document, error) {
	cleanName, err := validateUploadInput(up.origName, up.data)
	if err != nil {
		return Document{}, err
	}
	d, err := s.Get(id)
	if err != nil {
		return Document{}, err
	}
	prevBytes, _, err := s.FileBytes(id)
	if err != nil {
		return Document{}, fmt.Errorf("read current version bytes: %w", err)
	}
	oldRel := d.RelPath
	prevNum := max(d.VersionCount, 1)
	archRel, err := s.writeVersionArchive(d.ID, prevNum, d.OrigName, prevBytes)
	if err != nil {
		return Document{}, err
	}
	newRel, err := s.replaceActiveFile(oldRel, cleanName, up.data)
	if err != nil {
		_ = s.removeRel(archRel)
		return Document{}, err
	}
	nextNum := prevNum + 1
	updated, err := s.activateNewVersion(ctx, d, versionPayload{
		origName:     cleanName,
		relPath:      newRel,
		data:         up.data,
		versionNum:   nextNum,
		note:         strings.TrimSpace(up.note),
		autoAttached: up.autoAttached,
		summary:      fmt.Sprintf("Uploaded v%d (%s)", nextNum, cleanName),
		txHook: func(tx *sql.Tx) error {
			return insertArchivedVersionExec(tx, d, prevNum, archRel)
		},
	}, parser)
	if err != nil {
		if newRel != "" && newRel != oldRel {
			_ = s.removeRel(newRel)
		}
		_ = s.removeRel(archRel)
		return Document{}, err
	}
	if oldRel != "" && oldRel != newRel {
		_ = s.removeRel(oldRel)
	}
	return updated, nil
}

type versionPayload struct {
	origName     string
	relPath      string
	data         []byte
	versionNum   int
	note         string
	autoAttached bool
	summary      string
	txHook       func(*sql.Tx) error
}

func (s *Store) activateNewVersion(ctx context.Context, d Document, p versionPayload, parser Parser) (Document, error) {
	if d.IsLocal() {
		ctx = engine.WithoutSessionID(ctx)
	}
	prevFolder, prevState := d.Folder, d.State
	d.OrigName = p.origName
	d.RelPath = p.relPath
	d.SHA256 = sha256Hex(p.data)
	d.SizeBytes = int64(len(p.data))
	d.Mime = mimeOf(p.origName)
	d.PageCount = 0
	d.VersionCount = p.versionNum
	d.VersionNote = p.note
	d.DuplicateOf, d.DuplicateKind, d.DuplicateScore = "", "", 0
	d.VersionOf, d.VersionOfTitle, d.VersionOfNext, d.VersionScore, d.VersionReason = "", "", 0, 0, ""
	if p.autoAttached {
		d.AutoAttachedVersion = p.versionNum
	} else {
		d.AutoAttachedVersion = 0
	}
	d.Version++
	d.UpdatedAt = time.Now().UTC().Format(time.RFC3339)

	pages, pageCount, meta, err := s.extractDocPages(ctx, d.OrigName, p.data, parser)
	if err != nil {
		return s.failDocTx(d, err, p.txHook)
	}
	if pageCount > d.PageCount {
		d.PageCount = pageCount
	}
	ocrDegraded := s.runOCRStep(ctx, &d, p.data, pages, rendererOf(parser))
	if len(d.Pages) > d.PageCount {
		d.PageCount = len(d.Pages)
	}
	populatePreviewMeta(&d)
	fullText := joinPageText(d.Pages)
	d.textSimHash, _ = TextSimHash(fullText)
	s.applyExtraction(ctx, &d, fullText, meta, "")
	if prevFolder != "" {
		d.Folder = prevFolder
	}
	if ocrDegraded {
		d.Uncertain = cleanList(append(d.Uncertain, "ocr"))
	}
	d.DuplicateOf, d.DuplicateKind, d.DuplicateScore = "", "", 0
	d.VersionOf, d.VersionScore, d.VersionReason = "", 0, ""
	d.Uncertain = removeItem(removeItem(d.Uncertain, "duplicate"), "possible_version")
	items := ExtractLineItemsFromPages(d.Pages, d.Currency)
	if len(items) > 0 {
		applySumCheck(&d, CheckLineItemsSum(items, d.Amount, d.Currency))
		d.LineItems = items
	}
	if err := s.persistVersionUpdate(&d, items, prevState, p.summary, p.txHook); err != nil {
		return Document{}, err
	}
	return d, nil
}

func (s *Store) persistVersionUpdate(d *Document, items []LineItem, prevState, summary string, txHook func(*sql.Tx) error) error {
	if prevState == StateFiled && !DocNeedsAttention(*d) {
		d.State = StateFiled
	} else {
		d.State = StateNeedsYou
	}
	d.ErrorReason = ""
	d.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	if err := s.saveProcessedTxWithHook(*d, items, summary, txHook); err != nil {
		return err
	}
	s.PurgeThumbCache(d.ID)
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

// FileVersionBytes returns the untouched bytes and metadata of versionNum on document id.
func (s *Store) FileVersionBytes(id string, versionNum int) ([]byte, FileVersion, error) {
	if versionNum < 1 {
		return nil, FileVersion{}, ErrVersionNotFound
	}
	d, err := s.Get(id)
	if err != nil {
		return nil, FileVersion{}, err
	}
	if versionNum == max(d.VersionCount, 1) {
		raw, _, err := s.FileBytes(id)
		if err != nil {
			return nil, FileVersion{}, err
		}
		return raw, currentFileVersion(d), nil
	}
	fv, err := s.loadArchivedVersion(id, versionNum)
	if err != nil {
		return nil, FileVersion{}, err
	}
	raw, err := s.readFileRel(fv.StoredRelPath)
	return raw, fv, err
}

// PreviewFileVersion returns validated raster preview or rendered PDF page bytes for a specific versionNum.
func (s *Store) PreviewFileVersion(ctx context.Context, id string, versionNum, page, maxDim int, renderer parseclient.PDFRenderer) (*PreviewData, error) {
	if versionNum < 1 {
		return nil, ErrVersionNotFound
	}
	d, err := s.Get(id)
	if err != nil {
		return nil, err
	}
	if page < 1 {
		page = 1
	}
	if versionNum == max(d.VersionCount, 1) {
		if page == 1 && maxDim == 0 {
			return s.Preview(ctx, id, renderer)
		}
		if isPDFName(d.OrigName) {
			return s.RenderPDFPage(ctx, id, page, maxDim, renderer)
		}
		return s.Preview(ctx, id, renderer)
	}
	fv, err := s.loadArchivedVersion(id, versionNum)
	if err != nil {
		return nil, err
	}
	if isPDFName(fv.OrigName) {
		return s.renderHistoricalPDFPage(ctx, d, fv, histRenderReq{page: page, maxDim: maxDim}, renderer)
	}
	if mimeType, ok := safeRasterPreviewMime(fv.OrigName); ok {
		raw, err := s.readFileRel(fv.StoredRelPath)
		if err != nil {
			return nil, err
		}
		if !validRasterBytes(mimeType, raw) {
			return nil, ErrNoPreview
		}
		return &PreviewData{Data: raw, Mime: mimeType, Page: 1, PageCount: 1}, nil
	}
	return nil, ErrNoPreview
}

func (s *Store) writeVersionArchive(docID string, versionNum int, origName string, data []byte) (string, error) {
	if !isSafeCacheID(docID) || versionNum < 1 {
		return "", errors.New("invalid document version archive key")
	}
	safe := safeBaseName(origName)
	ext := filepath.Ext(safe)
	stem := strings.TrimSuffix(safe, ext)
	dir := path.Join(".tona", "versions", docID)
	if err := s.mkdirAllRel(dir); err != nil {
		return "", err
	}
	for i := 0; i < 64; i++ {
		base := fmt.Sprintf("v%d_%s%s", versionNum, stem, ext)
		if i > 0 {
			base = fmt.Sprintf("v%d_%s_%s%s", versionNum, stem, randomHex(4), ext)
		}
		rel := path.Join(dir, base)
		err := s.writeFileExclRel(rel, data)
		if errors.Is(err, os.ErrExist) {
			continue
		}
		if err != nil {
			return "", err
		}
		return rel, nil
	}
	return "", errors.New("could not allocate unique version archive file")
}

func (s *Store) replaceActiveFile(oldRel, newOrigName string, data []byte) (string, error) {
	dir := filepath.ToSlash(filepath.Dir(filepath.FromSlash(oldRel)))
	if dir == "." || dir == "" {
		dir = "Inbox"
	}
	return s.writeUnique(dir, safeBaseName(newOrigName), data)
}

func insertArchivedVersionExec(ex dbExecer, d Document, versionNum int, archRel string) error {
	_, _, pagesJSON := marshalMeta(d)
	created := d.UpdatedAt
	if versionNum == 1 && d.CreatedAt != "" {
		created = d.CreatedAt
	}
	note := d.VersionNote
	if note == "" && versionNum == 1 {
		note = "Initial version"
	}
	_, err := ex.Exec(`INSERT INTO document_file_versions(
		document_id, version_num, stored_rel_path, orig_name, sha256, size_bytes,
		page_count, note, extracted_text, pages_json, summary, created_at
	) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)`,
		d.ID, versionNum, archRel, d.OrigName, d.SHA256, d.SizeBytes,
		d.PageCount, note, joinPageText(d.Pages), pagesJSON, d.Summary, created)
	return err
}

func (s *Store) loadArchivedVersion(docID string, versionNum int) (FileVersion, error) {
	row := s.db.QueryRow(`SELECT id, document_id, version_num, stored_rel_path, orig_name, sha256, size_bytes,
		page_count, note, extracted_text, pages_json, summary, created_at
		FROM document_file_versions WHERE document_id = ? AND version_num = ?`, docID, versionNum)
	fv, err := scanFileVersion(row)
	if errors.Is(err, sql.ErrNoRows) {
		return FileVersion{}, ErrVersionNotFound
	}
	return fv, err
}

func currentFileVersion(d Document) FileVersion {
	num := max(d.VersionCount, 1)
	note := d.VersionNote
	if note == "" && num == 1 {
		note = "Initial version"
	}
	return FileVersion{
		DocumentID:    d.ID,
		VersionNum:    num,
		IsCurrent:     true,
		OrigName:      d.OrigName,
		FileExt:       d.FileExt,
		SHA256:        d.SHA256,
		SizeBytes:     d.SizeBytes,
		PageCount:     d.PageCount,
		HasPreview:    d.HasPreview,
		Note:          note,
		ExtractedText: joinPageText(d.Pages),
		Pages:         d.Pages,
		Summary:       d.Summary,
		AutoAttached:  d.AutoAttachedVersion == num && num > 1,
		CreatedAt:     d.UpdatedAt,
	}
}

func scanFileVersion(sc scanner) (FileVersion, error) {
	var fv FileVersion
	var pagesJSON string
	err := sc.Scan(&fv.ID, &fv.DocumentID, &fv.VersionNum, &fv.StoredRelPath, &fv.OrigName, &fv.SHA256, &fv.SizeBytes,
		&fv.PageCount, &fv.Note, &fv.ExtractedText, &pagesJSON, &fv.Summary, &fv.CreatedAt)
	if err != nil {
		return FileVersion{}, err
	}
	_ = json.Unmarshal([]byte(pagesJSON), &fv.Pages)
	fv.FileExt = strings.TrimPrefix(strings.ToLower(filepath.Ext(fv.OrigName)), ".")
	_, isImg := safeRasterPreviewMime(fv.OrigName)
	fv.HasPreview = isPDFName(fv.OrigName) || isImg
	if fv.PageCount < len(fv.Pages) {
		fv.PageCount = len(fv.Pages)
	}
	if fv.PageCount == 0 && isImg {
		fv.PageCount = 1
	}
	return fv, nil
}

func validateUploadInput(origName string, data []byte) (string, error) {
	origName = strings.ToValidUTF8(origName, "\uFFFD")
	cleanName := filepath.Base(strings.TrimSpace(origName))
	if cleanName == "" || cleanName == "." || cleanName == string(filepath.Separator) {
		return "", errors.New("filename is required")
	}
	if len(data) == 0 {
		return "", errors.New("file is empty")
	}
	if len(data) > MaxFileBytes {
		return "", fmt.Errorf("file is larger than %d MiB", MaxFileBytes>>20)
	}
	return cleanName, nil
}
