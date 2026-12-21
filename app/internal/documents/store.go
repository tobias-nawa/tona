// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Package documents stores user papers (letters, invoices, contracts, tax, insurance, health) in a user-picked folder
// with metadata, versions and page-level text positions in .tona/documents.db beside them. Original file bytes are
// never modified; filing moves the file into <Type>/<Year>/<readable-name>.<ext>.
package documents

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/tobias-nawa/tona/app/internal/migrate"
	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

// Document lifecycle states (always one clear state, never half-processed).
const (
	StateReading  = "reading"
	StateNeedsYou = "needs_you"
	StateFiled    = "filed"
	StateFailed   = "failed"
)

// MaxFileBytes matches parseclient.MaxInput (50 MiB).
const MaxFileBytes = parseclient.MaxInput

// ErrNotFound is returned when a document id does not exist.
var ErrNotFound = errors.New("document not found")

// Parser abstracts tona-parse so tests can supply deterministic PDF/spreadsheet results.
type Parser interface {
	Parse(ctx context.Context, kind parseclient.Kind, data []byte) (*parseclient.Result, error)
}

// SearchIndex connects Documents to the shared search index of tona-app (#279).
// IndexDocument updates page chunks after ingest/edit; RemoveDocument purges at once on delete.
type SearchIndex interface {
	IndexDocument(docID, ver, title string, pages []string) error
	RemoveDocument(docID string) error
}

// Document is one user document with its proposed or confirmed fields and extracted page positions.
type Document struct {
	ID                  string             `json:"id"`
	State               string             `json:"state"`
	ErrorReason         string             `json:"error_reason,omitempty"`
	OrigName            string             `json:"orig_name"`
	RelPath             string             `json:"rel_path"`
	SHA256              string             `json:"sha256"`
	SizeBytes           int64              `json:"size_bytes"`
	Mime                string             `json:"mime"`
	FileExt             string             `json:"file_ext,omitempty"`
	PageCount           int                `json:"page_count"`
	HasPreview          bool               `json:"has_preview"`
	Title               string             `json:"title"`
	Sender              string             `json:"sender"`
	DocType             string             `json:"doc_type"`
	Folder              string             `json:"folder"`
	Summary             string             `json:"summary,omitempty"`
	DocDate             string             `json:"doc_date"`
	Amount              string             `json:"amount"`
	Currency            string             `json:"currency"`
	Deadline            string             `json:"deadline"`
	DeadlineCalc        string             `json:"deadline_calc,omitempty"`
	LineSumError        string             `json:"line_sum_error,omitempty"`
	OCRStatus           string             `json:"ocr_status,omitempty"`
	PairedFile          string             `json:"paired_file,omitempty"`
	RetainUntil         string             `json:"retain_until,omitempty"`
	PastRetention       bool               `json:"past_retention,omitempty"`
	DuplicateOf         string             `json:"duplicate_of,omitempty"`
	DuplicateKind       string             `json:"duplicate_kind,omitempty"`
	DuplicateScore      float64            `json:"duplicate_score,omitempty"`
	Tags                []string           `json:"tags"`
	Uncertain           []string           `json:"uncertain"`
	Fields              []FieldValue       `json:"fields,omitempty"`
	LineItems           []LineItem         `json:"line_items,omitempty"`
	Pages               []parseclient.Page `json:"pages,omitempty"`
	StructuredJSON      json.RawMessage    `json:"structured_json,omitempty"`
	SearchLimitBytes    int                `json:"search_limit_bytes,omitempty"` // text bytes search covers, when the file is longer
	Scope               string             `json:"scope,omitempty"`
	ScopeOwner          string             `json:"scope_owner,omitempty"`
	Version             int                `json:"version"`
	VersionCount        int                `json:"version_count"`
	VersionNote         string             `json:"version_note,omitempty"`
	VersionOf           string             `json:"version_of,omitempty"`
	VersionOfTitle      string             `json:"version_of_title,omitempty"`
	VersionOfNext       int                `json:"version_of_next,omitempty"`
	VersionScore        float64            `json:"version_score,omitempty"`
	VersionReason       string             `json:"version_reason,omitempty"`
	AutoAttachedVersion int                `json:"auto_attached_version,omitempty"`
	CreatedAt           string             `json:"created_at"`
	UpdatedAt           string             `json:"updated_at"`
	textSimHash         string
}

// Version records one immutable snapshot of a document's fields and path so any change can be undone.
type Version struct {
	ID        int64  `json:"id"`
	DocID     string `json:"doc_id"`
	Version   int    `json:"version"`
	Actor     string `json:"actor"`
	Summary   string `json:"summary"`
	CreatedAt string `json:"created_at"`
}

// Counts feeds the sidebar navigation (All, Deadlines, Needs attention, folders, and legacy counts).
type Counts struct {
	Inbox         int            `json:"inbox"`
	Deadlines     int            `json:"deadlines"`
	Attention     int            `json:"attention"`
	All           int            `json:"all"`
	PastRetention int            `json:"past_retention"`
	Duplicates    int            `json:"duplicates"`
	ByType        map[string]int `json:"by_type"`
	Folders       map[string]int `json:"folders"`
}

// Settings holds user preferences for the Documents workspace. AutoFileWhenSure is on by default.
type Settings struct {
	AutoFileWhenSure  bool     `json:"auto_file_when_sure"`
	WatchFolders      []string `json:"watch_folders"`
	FilingPreferences string   `json:"filing_preferences"`
}

// Filter narrows List results by sidebar view, folder path, document type, or scope.
type Filter struct {
	View       string // "all", "deadlines", "attention", "folder", "inbox", "unpaid_month", "tax_2025", "past_retention", "duplicates"
	Folder     string
	DocType    string
	SharedOnly bool
	Now        time.Time // optional clock override for deterministic tests
}

// FieldPatch carries user or model edits to a document's metadata, folder, summary, and schema fields.
type FieldPatch struct {
	Title     *string           `json:"title,omitempty"`
	Sender    *string           `json:"sender,omitempty"`
	DocType   *string           `json:"doc_type,omitempty"`
	Folder    *string           `json:"folder,omitempty"`
	Summary   *string           `json:"summary,omitempty"`
	DocDate   *string           `json:"doc_date,omitempty"`
	Amount    *string           `json:"amount,omitempty"`
	Currency  *string           `json:"currency,omitempty"`
	Deadline  *string           `json:"deadline,omitempty"`
	Tags      []string          `json:"tags,omitempty"`
	Uncertain []string          `json:"uncertain,omitempty"`
	Fields    map[string]string `json:"fields,omitempty"`
	HasTags   bool              `json:"-"`
	HasUncert bool              `json:"-"`
}

// Any reports whether the library holds at least one document.
func (s *Store) Any() bool {
	var one int
	return s.db != nil && s.db.QueryRow("SELECT 1 FROM documents LIMIT 1").Scan(&one) == nil
}

// Store owns the documents folder and its .tona/documents.db database.
type Store struct {
	mu              sync.Mutex
	root            string
	rootFS          *os.Root
	db              *sql.DB
	gen             atomic.Uint64
	flights         idemFlights
	renders         pdfRenderPool
	Extractor       Extractor        // optional LLM field extractor (#278); falls back to heuristics when nil
	QueryPlanner    QueryPlanner     // optional LLM QueryPlan generator (#281); falls back to InferQueryPlan when nil
	Reorganizer     Reorganizer      // optional LLM full-tree folder reorganizer (#656); falls back to deterministic planner
	VersionDetector VersionDetector  // optional LLM version detector (#659); falls back to deterministic signals when nil
	OCR             OCRClient        // optional vision OCR client (#274/#275); degrades gracefully when nil or unavailable
	Transcriber     AudioTranscriber // optional speech-to-text client for audio uploads; degrades cleanly when nil
	Index           SearchIndex      // optional shared search index (#279)
	DeadlinesSink   DeadlineSink     // optional reminder sink into schedule.Store (#280)
}

// Open initializes the documents directory, Inbox/, .tona/, and .tona/documents.db.
func Open(root string) (*Store, error) {
	abs, err := filepath.Abs(root)
	if err != nil {
		return nil, err
	}
	if err := os.MkdirAll(abs, 0o700); err != nil {
		return nil, err
	}
	info, err := os.Lstat(abs)
	if err != nil || !info.IsDir() || info.Mode()&os.ModeSymlink != 0 {
		return nil, fmt.Errorf("documents folder %s must be a directory, not a symbolic link", abs)
	}
	rootFS, err := os.OpenRoot(abs)
	if err != nil {
		return nil, fmt.Errorf("open documents root: %w", err)
	}
	s := &Store{root: abs, rootFS: rootFS}
	for _, dir := range []string{"Inbox", ".tona"} {
		if err := s.mkdirAllRel(dir); err != nil {
			_ = rootFS.Close()
			return nil, err
		}
	}
	if runtime.GOOS != "windows" {
		if d, err := rootFS.Open(".tona"); err == nil {
			_ = d.Chmod(0o700)
			_ = d.Close()
		}
	}
	dbPath := filepath.Join(abs, ".tona", "documents.db")
	f, err := rootFS.OpenFile(".tona/documents.db", os.O_RDWR|os.O_CREATE|openFlags, 0o600)
	if err != nil {
		_ = rootFS.Close()
		return nil, err
	}
	_ = f.Close()
	db, err := migrate.OpenSQLite(dbPath, migrate.OpenOptions{
		Pragmas:      documentsPragmas,
		MaxOpenConns: 4,
	}, schemaSteps())
	if err != nil {
		_ = rootFS.Close()
		return nil, fmt.Errorf("migrate documents schema: %w", err)
	}
	s.db = db
	return s, nil
}

// Root returns the absolute path of the documents folder.
func (s *Store) Root() string { return s.root }

// Gen returns a monotonically increasing revision counter bumped on every document write or delete.
func (s *Store) Gen() uint64 { return s.gen.Load() }

// Close drains in-flight PDF renders, checkpoints WAL, and closes the SQLite database and root handle.
func (s *Store) Close() error {
	s.renders.Close()
	var err error
	if s.db != nil {
		_, _ = s.db.Exec("PRAGMA wal_checkpoint(TRUNCATE)")
		err = errors.Join(err, s.db.Close())
	}
	if s.rootFS != nil {
		err = errors.Join(err, s.rootFS.Close())
	}
	return err
}

// Settings returns the current document settings (auto_file_when_sure is true by default).
func (s *Store) Settings() (Settings, error) {
	out := Settings{AutoFileWhenSure: true, WatchFolders: []string{}}
	rows, err := s.db.Query(`SELECT k, v FROM document_settings`)
	if err != nil {
		return out, err
	}
	defer rows.Close()
	for rows.Next() {
		var k, v string
		if err := rows.Scan(&k, &v); err != nil {
			return out, err
		}
		switch k {
		case "auto_file_when_sure":
			out.AutoFileWhenSure = v == "true"
		case "watch_folders":
			_ = json.Unmarshal([]byte(v), &out.WatchFolders)
		case "filing_preferences":
			out.FilingPreferences = v
		}
	}
	if out.WatchFolders == nil {
		out.WatchFolders = []string{}
	}
	return out, rows.Err()
}

// UpdateSettings persists document preferences.
func (s *Store) UpdateSettings(st Settings) (Settings, error) {
	if st.WatchFolders == nil {
		st.WatchFolders = []string{}
	}
	st.FilingPreferences = strings.TrimSpace(st.FilingPreferences)
	auto := "false"
	if st.AutoFileWhenSure {
		auto = "true"
	}
	wf, err := json.Marshal(st.WatchFolders)
	if err != nil {
		return st, err
	}
	pairs := [][2]string{
		{"auto_file_when_sure", auto},
		{"watch_folders", string(wf)},
		{"filing_preferences", st.FilingPreferences},
	}
	for _, kv := range pairs {
		if _, err := s.db.Exec(
			`INSERT INTO document_settings(k, v) VALUES(?, ?) ON CONFLICT(k) DO UPDATE SET v = excluded.v`,
			kv[0], kv[1],
		); err != nil {
			return st, err
		}
	}
	return st, nil
}

// Get loads one document by id, including its per-page text, word boxes, grounded fields, line items, and retention.
func (s *Store) Get(id string) (Document, error) {
	row := s.db.QueryRow(`SELECT d.id, d.state, d.error_reason, d.orig_name, d.rel_path, d.sha256, d.size_bytes, d.mime,
		d.title, d.sender, d.doc_type, d.folder, d.summary, d.doc_date, d.amount, d.currency, d.deadline, d.deadline_calc,
		d.line_sum_error, d.ocr_status, d.paired_file,
		d.duplicate_of, d.duplicate_kind, d.duplicate_score, d.text_simhash,
		d.tags_json, d.uncertain_json,
		COALESCE(NULLIF(dp.pages_json, ''), d.pages_json, '[]'), d.page_count,
		COALESCE(NULLIF(dp.structured_json, ''), d.structured_json, '{}'),
		d.scope, d.scope_owner, d.version,
		d.version_count, d.version_note, d.version_of, d.version_score, d.version_reason, d.auto_attached_version,
		d.created_at, d.updated_at
		FROM documents d LEFT JOIN document_pages dp ON dp.doc_id = d.id WHERE d.id = ?`, id)
	d, err := scanDoc(row, true)
	if errors.Is(err, sql.ErrNoRows) {
		return Document{}, ErrNotFound
	}
	if err != nil {
		return Document{}, err
	}
	s.populateVersionOfMeta(&d)
	if fields, err := s.Fields(id); err == nil {
		d.Fields = fields
	}
	if items, err := s.LineItems(id); err == nil && len(items) > 0 {
		d.LineItems = items
	}
	if policies, err := s.RetentionPolicies(); err == nil {
		applyRetention(&d, policies, time.Now().UTC())
	}
	d.SearchLimitBytes = searchLimitBytes(d)
	return d, nil
}

// Versions returns the version history of one document, newest first.
func (s *Store) Versions(id string) ([]Version, error) {
	rows, err := s.db.Query(`SELECT id, doc_id, version, actor, summary, created_at
		FROM document_versions WHERE doc_id = ? ORDER BY version DESC`, id)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := []Version{}
	for rows.Next() {
		var v Version
		if err := rows.Scan(&v.ID, &v.DocID, &v.Version, &v.Actor, &v.Summary, &v.CreatedAt); err != nil {
			return nil, err
		}
		out = append(out, v)
	}
	return out, rows.Err()
}

// List returns documents matching filter (without heavy page word boxes) and sidebar counts.
func (s *Store) List(f Filter) ([]Document, Counts, error) {
	now := f.Now
	if now.IsZero() {
		now = time.Now().UTC()
	}
	policies, _ := s.RetentionPolicies()
	rows, err := s.db.Query(`SELECT id, state, error_reason, orig_name, rel_path, sha256, size_bytes, mime,
		title, sender, doc_type, folder, summary, doc_date, amount, currency, deadline, deadline_calc,
		line_sum_error, ocr_status, paired_file,
		duplicate_of, duplicate_kind, duplicate_score, text_simhash,
		tags_json, uncertain_json, '[]', page_count, '{}', scope, scope_owner, version,
		version_count, version_note, version_of, version_score, version_reason, auto_attached_version,
		created_at, updated_at
		FROM documents ORDER BY updated_at DESC, id DESC`)
	if err != nil {
		return nil, Counts{}, err
	}
	defer rows.Close()
	all := []Document{}
	for rows.Next() {
		d, err := scanDoc(rows, false)
		if err != nil {
			return nil, Counts{}, err
		}
		if f.SharedOnly && d.IsLocal() {
			continue
		}
		applyRetention(&d, policies, now)
		all = append(all, d)
	}
	if err := rows.Err(); err != nil {
		return nil, Counts{}, err
	}
	populateVersionOfMetaList(all)
	counts := computeCounts(all)
	if explicit, err := s.explicitFolders(); err == nil {
		for _, p := range explicit {
			for _, anc := range folderAncestors(p) {
				if _, ok := counts.Folders[anc]; !ok {
					counts.Folders[anc] = 0
				}
			}
		}
	}
	out := []Document{}
	for _, d := range all {
		if matchesFilter(d, f, now) {
			out = append(out, d)
		}
	}
	return out, counts, nil
}

// Delete removes a document's database record (cascading fields/versions/lines), its file on disk,
// and purges its indexed chunks immediately (#279).
func (s *Store) Delete(id string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.deleteLocked(id)
}

func (s *Store) deleteLocked(id string) error {
	d, err := s.Get(id)
	if err != nil {
		return err
	}
	if _, err := s.db.Exec(`DELETE FROM documents WHERE id = ?`, id); err != nil {
		return err
	}
	_ = s.removeRel(d.RelPath)
	if d.PairedFile != "" {
		_ = s.removeRel(d.PairedFile)
	}
	s.purgeVersionArchive(id)
	s.PurgeThumbCache(id)
	s.gen.Add(1)
	s.removeDeadlineReminder(id)
	if s.Index != nil {
		return s.Index.RemoveDocument(id)
	}
	return nil
}

// FileBytes returns the untouched original bytes of a document on disk.
func (s *Store) FileBytes(id string) ([]byte, Document, error) {
	d, err := s.Get(id)
	if err != nil {
		return nil, Document{}, err
	}
	data, err := s.readFileRel(d.RelPath)
	return data, d, err
}

type scanner interface{ Scan(dest ...any) error }

func scanDoc(sc scanner, withPages bool) (Document, error) {
	var d Document
	var tagsJSON, uncertJSON, pagesJSON, structJSON string
	err := sc.Scan(&d.ID, &d.State, &d.ErrorReason, &d.OrigName, &d.RelPath, &d.SHA256, &d.SizeBytes, &d.Mime,
		&d.Title, &d.Sender, &d.DocType, &d.Folder, &d.Summary, &d.DocDate, &d.Amount, &d.Currency, &d.Deadline, &d.DeadlineCalc,
		&d.LineSumError, &d.OCRStatus, &d.PairedFile,
		&d.DuplicateOf, &d.DuplicateKind, &d.DuplicateScore, &d.textSimHash,
		&tagsJSON, &uncertJSON, &pagesJSON, &d.PageCount, &structJSON, &d.Scope, &d.ScopeOwner, &d.Version,
		&d.VersionCount, &d.VersionNote, &d.VersionOf, &d.VersionScore, &d.VersionReason, &d.AutoAttachedVersion,
		&d.CreatedAt, &d.UpdatedAt)
	if err != nil {
		return Document{}, err
	}
	if d.VersionCount < 1 {
		d.VersionCount = 1
	}
	d.Scope = d.EffectiveScope()
	_ = json.Unmarshal([]byte(tagsJSON), &d.Tags)
	_ = json.Unmarshal([]byte(uncertJSON), &d.Uncertain)
	if d.Tags == nil {
		d.Tags = []string{}
	}
	if d.Uncertain == nil {
		d.Uncertain = []string{}
	}
	if withPages {
		_ = json.Unmarshal([]byte(pagesJSON), &d.Pages)
		d.StructuredJSON = NormalizeStructuredJSON([]byte(structJSON))
	}
	populatePreviewMeta(&d)
	return d, nil
}
