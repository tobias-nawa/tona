// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

// Scope values for per-document isolation (#606).
const (
	ScopeShared = "shared"
	ScopeLocal  = "local"
)

// ErrInvalidScope is returned when a scope string is neither "shared" nor "local".
var ErrInvalidScope = errors.New("scope must be shared or local")

// NormalizeScope validates and normalizes a scope string ("shared" default or "local").
func NormalizeScope(raw string) (string, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "", ScopeShared:
		return ScopeShared, nil
	case ScopeLocal:
		return ScopeLocal, nil
	default:
		return "", ErrInvalidScope
	}
}

// IsLocal reports whether a document is isolated to its ScopeOwner.
func (d Document) IsLocal() bool { return d.Scope == ScopeLocal }

// EffectiveScope returns "local" or "shared".
func (d Document) EffectiveScope() string {
	if d.Scope == ScopeLocal {
		return ScopeLocal
	}
	return ScopeShared
}

// VisibleTo reports whether a document is visible to the given owner (chat id or note path).
func (d Document) VisibleTo(owner string) bool {
	if !d.IsLocal() {
		return true
	}
	owner = strings.TrimSpace(owner)
	return owner != "" && d.ScopeOwner == owner
}

func addScopeCond(conds *[]string, args *[]any, owner string, includeLocal bool) {
	if includeLocal {
		return
	}
	if owner = strings.TrimSpace(owner); owner != "" {
		*conds = append(*conds, "(d.scope != 'local' OR d.scope_owner = ?)")
		*args = append(*args, owner)
		return
	}
	*conds = append(*conds, "d.scope != 'local'")
}

// SetScope updates a document's scope ("shared" or "local") and optional owner, and syncs the shared search index.
func (s *Store) SetScope(id, scope, owner string) (Document, error) {
	norm, err := NormalizeScope(scope)
	if err != nil {
		return Document{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	d, err := s.Get(id)
	if err != nil {
		return Document{}, err
	}
	if norm == ScopeLocal {
		d.Scope = ScopeLocal
		if cleaned := strings.TrimSpace(owner); cleaned != "" {
			d.ScopeOwner = cleaned
		}
		clearLocalLinkFields(&d)
	} else {
		d.Scope = ScopeShared
		d.ScopeOwner = ""
	}
	d.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	if err := s.persistScopeChange(d); err != nil {
		return Document{}, err
	}
	s.syncAfterScopeChange(d)
	return d, nil
}

func clearLocalLinkFields(d *Document) {
	d.VersionOf, d.VersionOfTitle, d.VersionOfNext = "", "", 0
	d.VersionScore, d.VersionReason = 0, ""
	d.DuplicateOf, d.DuplicateKind, d.DuplicateScore = "", "", 0
	d.Uncertain = removeItem(removeItem(d.Uncertain, "possible_version"), "duplicate")
}

func (s *Store) persistScopeChange(d Document) error {
	if !d.IsLocal() {
		_, err := s.db.Exec(`UPDATE documents SET scope=?, scope_owner=?, updated_at=? WHERE id=?`,
			d.Scope, d.ScopeOwner, d.UpdatedAt, d.ID)
		return err
	}
	tx, err := s.db.BeginTx(context.Background(), nil)
	if err != nil {
		return err
	}
	defer func() { _ = tx.Rollback() }()
	uncert, _ := json.Marshal(nonNil(d.Uncertain))
	if _, err := tx.Exec(`UPDATE documents SET
		scope=?, scope_owner=?,
		version_of='', version_score=0, version_reason='',
		duplicate_of='', duplicate_kind='', duplicate_score=0,
		uncertain_json=?, updated_at=? WHERE id=?`,
		d.Scope, d.ScopeOwner, string(uncert), d.UpdatedAt, d.ID); err != nil {
		return err
	}
	if err := clearIncomingLinksToLocalTx(tx, d.ID, d.UpdatedAt); err != nil {
		return err
	}
	return tx.Commit()
}

type linkedDocRow struct {
	id            string
	versionOf     string
	duplicateOf   string
	uncertainJSON string
}

func clearIncomingLinksToLocalTx(tx *sql.Tx, targetID, updatedAt string) error {
	rows, err := tx.Query(`SELECT id, version_of, duplicate_of, uncertain_json FROM documents WHERE version_of = ? OR duplicate_of = ?`,
		targetID, targetID)
	if err != nil {
		return err
	}
	var linked []linkedDocRow
	for rows.Next() {
		var r linkedDocRow
		if err := rows.Scan(&r.id, &r.versionOf, &r.duplicateOf, &r.uncertainJSON); err != nil {
			_ = rows.Close()
			return err
		}
		linked = append(linked, r)
	}
	if err := rows.Err(); err != nil {
		_ = rows.Close()
		return err
	}
	if err := rows.Close(); err != nil {
		return err
	}
	for _, r := range linked {
		if err := clearIncomingLinkRowTx(tx, r, targetID, updatedAt); err != nil {
			return err
		}
	}
	return nil
}

func clearIncomingLinkRowTx(tx *sql.Tx, r linkedDocRow, targetID, updatedAt string) error {
	var uncertain []string
	_ = json.Unmarshal([]byte(r.uncertainJSON), &uncertain)
	if r.versionOf == targetID {
		uncertain = removeItem(uncertain, "possible_version")
		b, _ := json.Marshal(nonNil(uncertain))
		if _, err := tx.Exec(`UPDATE documents SET version_of='', version_score=0, version_reason='', uncertain_json=?, updated_at=? WHERE id=?`,
			string(b), updatedAt, r.id); err != nil {
			return err
		}
	}
	if r.duplicateOf == targetID {
		uncertain = removeItem(uncertain, "duplicate")
		b, _ := json.Marshal(nonNil(uncertain))
		if _, err := tx.Exec(`UPDATE documents SET duplicate_of='', duplicate_kind='', duplicate_score=0, uncertain_json=?, updated_at=? WHERE id=?`,
			string(b), updatedAt, r.id); err != nil {
			return err
		}
	}
	return nil
}

func (s *Store) syncAfterScopeChange(d Document) {
	s.gen.Add(1)
	if s.Index != nil {
		if d.IsLocal() {
			_ = s.Index.RemoveDocument(d.ID)
		} else {
			s.indexDoc(d)
		}
	}
	if d.IsLocal() {
		s.PurgeThumbCache(d.ID)
		s.removeDeadlineReminder(d.ID)
	} else {
		s.syncDeadlineReminder(d)
	}
}

// filterVisibleHits double-checks search hits against current document scope before returning them.
func (s *Store) filterVisibleHits(hits []TextHit, owner string, includeLocal bool) []TextHit {
	if includeLocal || len(hits) == 0 {
		return hits
	}
	out := make([]TextHit, 0, len(hits))
	for _, h := range hits {
		var scope, scopeOwner string
		if err := s.db.QueryRow(`SELECT scope, scope_owner FROM documents WHERE id = ?`, h.DocID).Scan(&scope, &scopeOwner); err != nil {
			continue
		}
		if scope == ScopeLocal && (strings.TrimSpace(owner) == "" || scopeOwner != strings.TrimSpace(owner)) {
			continue
		}
		out = append(out, h)
	}
	return out
}

// searchOwnedLocalPages searches only local documents owned by owner so owner chats can still search their own files.
func (s *Store) searchOwnedLocalPages(owner, query string, limit int) []TextHit {
	rows, err := s.db.Query(`SELECT d.id, d.orig_name, d.title,
		COALESCE(NULLIF(dp.pages_json, ''), d.pages_json, '[]'),
		COALESCE(NULLIF(dp.structured_json, ''), d.structured_json, '{}')
		FROM documents d LEFT JOIN document_pages dp ON dp.doc_id = d.id
		WHERE d.scope = 'local' AND d.scope_owner = ? ORDER BY d.updated_at DESC`, owner)
	if err != nil {
		return nil
	}
	defer rows.Close()
	terms := strings.Fields(strings.ToLower(query))
	if len(terms) == 0 {
		return nil
	}
	var out []TextHit
	for rows.Next() && len(out) < limit {
		var id, origName, title, pagesJSON, structJSON string
		if err := rows.Scan(&id, &origName, &title, &pagesJSON, &structJSON); err != nil {
			continue
		}
		if title == "" {
			title = origName
		}
		var pages []parseclient.Page
		_ = json.Unmarshal([]byte(pagesJSON), &pages)
		for i, text := range pageStringsWithMeta(origName, pages, json.RawMessage(structJSON)) {
			if matchAllTerms(strings.ToLower(text), terms) {
				out = append(out, TextHit{DocID: id, Title: title, Page: i + 1, Snippet: clipSnippet(text, terms[0])})
				if len(out) >= limit {
					break
				}
			}
		}
	}
	return out
}

func matchAllTerms(lower string, terms []string) bool {
	for _, t := range terms {
		if !strings.Contains(lower, t) {
			return false
		}
	}
	return true
}

func clipSnippet(text, term string) string {
	flat := strings.Join(strings.Fields(text), " ")
	if len(flat) <= 180 {
		return flat
	}
	lower := strings.ToLower(flat)
	idx := strings.Index(lower, strings.ToLower(term))
	if idx >= 0 && len(lower) != len(flat) {
		idx = mapLowerOffset(flat, idx)
	}
	start := 0
	if idx > 40 {
		start = min(idx-40, len(flat))
	}
	for start > 0 && start < len(flat) && !utf8.RuneStart(flat[start]) {
		start--
	}
	end := min(len(flat), start+180)
	for end > start && end < len(flat) && !utf8.RuneStart(flat[end]) {
		end--
	}
	return flat[start:end]
}

// mapLowerOffset translates a byte offset in strings.ToLower(orig) back to the matching rune boundary in orig.
func mapLowerOffset(orig string, lowerIdx int) int {
	if lowerIdx <= 0 {
		return 0
	}
	lowerPos := 0
	for origPos, r := range orig {
		if lowerPos >= lowerIdx {
			return origPos
		}
		lowerPos += utf8.RuneLen(unicode.ToLower(r))
	}
	return len(orig)
}

func appendOwnedHits(base, extra []TextHit, limit int) []TextHit {
	seen := make(map[string]bool, len(base))
	for _, h := range base {
		seen[fmt.Sprintf("%s:%d", h.DocID, h.Page)] = true
	}
	for _, h := range extra {
		if len(base) >= limit {
			break
		}
		key := fmt.Sprintf("%s:%d", h.DocID, h.Page)
		if !seen[key] {
			seen[key] = true
			base = append(base, h)
		}
	}
	return base
}

// LocalIDs returns IDs of local-only documents for session and graph filtering.
func (s *Store) LocalIDs() []string {
	rows, err := s.db.Query(`SELECT id FROM documents WHERE scope = 'local'`)
	if err != nil {
		return nil
	}
	defer rows.Close()
	var out []string
	for rows.Next() {
		var id string
		if rows.Scan(&id) == nil && id != "" {
			out = append(out, id)
		}
	}
	return out
}

// LocalIdentifiers returns IDs, original names, and relative paths of local-only documents for graph filtering.
func (s *Store) LocalIdentifiers() []string {
	rows, err := s.db.Query(`SELECT id, orig_name, rel_path FROM documents WHERE scope = 'local'`)
	if err != nil {
		return nil
	}
	defer rows.Close()
	var out []string
	for rows.Next() {
		var id, orig, rel string
		if rows.Scan(&id, &orig, &rel) == nil {
			out = append(out, id, orig, rel)
		}
	}
	return out
}

// OwnedLocalTexts returns full extracted texts of local-only documents owned by owner (used by PrivacyGuard).
func (s *Store) OwnedLocalTexts(owner string, limit int) ([]TextHit, error) {
	owner = strings.TrimSpace(owner)
	if owner == "" {
		return nil, nil
	}
	if limit <= 0 {
		limit = 50
	}
	rows, err := s.db.Query(`SELECT d.id, d.orig_name, d.title,
		COALESCE(NULLIF(dp.pages_json, ''), d.pages_json, '[]'),
		COALESCE(NULLIF(dp.structured_json, ''), d.structured_json, '{}')
		FROM documents d LEFT JOIN document_pages dp ON dp.doc_id = d.id
		WHERE d.scope = 'local' AND d.scope_owner = ? ORDER BY d.updated_at DESC LIMIT ?`, owner, limit)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []TextHit
	for rows.Next() {
		var id, origName, title, pagesJSON, structJSON string
		if err := rows.Scan(&id, &origName, &title, &pagesJSON, &structJSON); err != nil {
			return nil, err
		}
		if title == "" {
			title = origName
		}
		var pages []parseclient.Page
		_ = json.Unmarshal([]byte(pagesJSON), &pages)
		joined := strings.Join(pageStringsWithMeta(origName, pages, json.RawMessage(structJSON)), "\n")
		out = append(out, TextHit{DocID: id, Title: title, Page: 1, Snippet: joined})
	}
	return out, rows.Err()
}

const maxLocalDocBytes = 128 << 10

// LocalText holds bounded extracted text and ownership metadata of one local-only document (used by PrivacyGuard).
type LocalText struct {
	DocID      string
	Title      string
	ScopeOwner string
	Text       string
}

// AllLocalTexts returns bounded extracted texts of all local-only documents, prioritizing priorityOwner first.
func (s *Store) AllLocalTexts(priorityOwner string, limit, maxTotalBytes int) ([]LocalText, error) {
	if limit <= 0 {
		limit = 200
	}
	if maxTotalBytes <= 0 {
		maxTotalBytes = 4 << 20
	}
	owner := strings.TrimSpace(priorityOwner)
	rows, err := s.db.Query(`SELECT d.id, d.orig_name, d.title, d.scope_owner,
		COALESCE(NULLIF(dp.pages_json, ''), d.pages_json, '[]'),
		COALESCE(NULLIF(dp.structured_json, ''), d.structured_json, '{}')
		FROM documents d LEFT JOIN document_pages dp ON dp.doc_id = d.id
		WHERE d.scope = 'local'
		ORDER BY CASE WHEN ? != '' AND d.scope_owner = ? THEN 0 ELSE 1 END, d.updated_at DESC
		LIMIT ?`, owner, owner, limit)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []LocalText
	totalBytes := 0
	for rows.Next() && totalBytes < maxTotalBytes {
		var id, origName, title, scopeOwner, pagesJSON, structJSON string
		if err := rows.Scan(&id, &origName, &title, &scopeOwner, &pagesJSON, &structJSON); err != nil {
			return nil, err
		}
		if title == "" {
			title = origName
		}
		var pages []parseclient.Page
		_ = json.Unmarshal([]byte(pagesJSON), &pages)
		joined := strings.Join(pageStringsWithMeta(origName, pages, json.RawMessage(structJSON)), "\n")
		rem := min(maxLocalDocBytes, maxTotalBytes-totalBytes)
		joined = clipUTF8Bytes(joined, rem)
		totalBytes += len(joined)
		out = append(out, LocalText{DocID: id, Title: title, ScopeOwner: scopeOwner, Text: joined})
	}
	return out, rows.Err()
}

func clipUTF8Bytes(s string, maxBytes int) string {
	if maxBytes <= 0 {
		return ""
	}
	if len(s) <= maxBytes {
		return s
	}
	n := maxBytes
	for n > 0 && !utf8.RuneStart(s[n]) {
		n--
	}
	return s[:n]
}
