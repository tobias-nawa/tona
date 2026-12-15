// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package notes

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"strings"
	"unicode/utf8"
)

// Scope values for per-note isolation (#606).
const (
	ScopeShared = "shared"
	ScopeLocal  = "local"
)

// NormalizeScope validates and normalizes a scope string ("shared" default or "local").
func NormalizeScope(raw string) (string, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "", ScopeShared:
		return ScopeShared, nil
	case ScopeLocal:
		return ScopeLocal, nil
	default:
		return "", ErrInvalid
	}
}

func (s *Store) loadScopes() error {
	st, err := s.statStamp(scopesFile)
	if err != nil {
		return err
	}
	if !st.exists {
		s.scopes = map[string]string{}
		s.scopesStat = st
		return nil
	}
	data, err := s.readFile(scopesFile)
	if errors.Is(err, os.ErrNotExist) {
		s.scopes = map[string]string{}
		s.scopesStat = fileStamp{}
		return nil
	}
	if err != nil {
		return err
	}
	var m map[string]string
	if err := json.Unmarshal(data, &m); err != nil {
		return fmt.Errorf("notes scopes: %w", err)
	}
	next := make(map[string]string, len(m))
	for k, v := range m {
		if v == ScopeLocal {
			next[k] = ScopeLocal
		}
	}
	s.scopes = next
	s.scopesStat = st
	return nil
}

func (s *Store) reloadScopesIfChangedLocked() error {
	st, err := s.statStamp(scopesFile)
	if err != nil {
		return err
	}
	if st == s.scopesStat {
		return nil
	}
	if err := s.loadScopes(); err != nil {
		return err
	}
	s.gen.Add(1)
	return nil
}

func (s *Store) saveScopesLocked() error {
	data, err := json.MarshalIndent(s.scopes, "", "  ")
	if err != nil {
		return err
	}
	if err := s.writeFile(scopesFile, data); err != nil {
		return err
	}
	if st, err := s.statStamp(scopesFile); err == nil {
		s.scopesStat = st
	}
	return nil
}

// HasLocalFrontmatter reports whether a Markdown page opens with YAML frontmatter declaring `scope: local`.
func HasLocalFrontmatter(text string) bool {
	if !strings.HasPrefix(text, "---\n") && !strings.HasPrefix(text, "---\r\n") {
		return false
	}
	lines := strings.Split(strings.ReplaceAll(text, "\r\n", "\n"), "\n")
	for i := 1; i < len(lines) && i < 40; i++ {
		line := strings.TrimSpace(lines[i])
		if line == "---" || line == "..." {
			return false
		}
		if k, v, ok := strings.Cut(line, ":"); ok {
			val := strings.Trim(strings.TrimSpace(v), `"'`)
			if strings.EqualFold(strings.TrimSpace(k), "scope") && strings.EqualFold(val, ScopeLocal) {
				return true
			}
		}
	}
	return false
}

func isPrefixFold(path, dir string) bool {
	lp, ld := strings.ToLower(path), strings.ToLower(dir)
	return lp == ld || strings.HasPrefix(lp, ld+"/")
}

func (s *Store) hasSidecarLocalLocked(p string) bool {
	if err := s.reloadScopesIfChangedLocked(); err != nil {
		return true // fail closed if scopes sidecar became unreadable or corrupt
	}
	for k, v := range s.scopes {
		if v == ScopeLocal && isPrefixFold(p, k) {
			return true
		}
	}
	return false
}

func findChildFold(kids []child, seg string) (child, bool) {
	for _, c := range kids {
		if strings.EqualFold(c.name, seg) {
			return c, true
		}
	}
	return child{}, false
}

// hasFrontmatterLocalAncestorLocked walks segs from top to leaf, matching existing pages case-insensitively
// so APFS/NTFS case-variant paths inherit frontmatter `scope: local` on all operating systems.
func (s *Store) hasFrontmatterLocalAncestorLocked(segs []string) bool {
	cur := make([]string, 0, len(segs))
	for _, seg := range segs {
		next := append(cur, seg)
		if file, err := s.exists(fileOf(next)); err == nil && file {
			cur = next
			if text, rerr := s.readText(cur); rerr == nil && HasLocalFrontmatter(text) {
				return true
			}
			continue
		}
		if s.isDir(dirOf(next)) {
			cur = next
			continue
		}
		kids, err := s.children(cur)
		if err != nil {
			return false
		}
		matched, ok := findChildFold(kids, seg)
		if !ok {
			return false
		}
		cur = append(cur, matched.name)
		if matched.file {
			if text, rerr := s.readText(cur); rerr == nil && HasLocalFrontmatter(text) {
				return true
			}
		}
	}
	return false
}

func (s *Store) effectiveScopeLocked(p string, segs []string, text string) string {
	if HasLocalFrontmatter(text) || s.hasSidecarLocalLocked(p) {
		return ScopeLocal
	}
	if len(segs) > 1 && s.hasFrontmatterLocalAncestorLocked(segs[:len(segs)-1]) {
		return ScopeLocal
	}
	return ScopeShared
}

func (s *Store) isLocalLocked(p string, segs []string, _ bool) bool {
	if s.hasSidecarLocalLocked(p) {
		return true
	}
	return s.hasFrontmatterLocalAncestorLocked(segs)
}

func (s *Store) remapScopesLocked(from, to string) {
	if err := s.reloadScopesIfChangedLocked(); err != nil {
		return
	}
	changed := false
	fromSegs := strings.Split(from, "/")
	next := make(map[string]string, len(s.scopes))
	for k, v := range s.scopes {
		if isPrefixFold(k, from) {
			kSegs := strings.Split(k, "/")
			remapped := to
			if len(kSegs) > len(fromSegs) {
				remapped = to + "/" + strings.Join(kSegs[len(fromSegs):], "/")
			}
			next[remapped] = v
			changed = true
		} else {
			next[k] = v
		}
	}
	if changed {
		s.scopes = next
		_ = s.saveScopesLocked()
	}
}

// SetScope updates a note's scope ("shared" or "local") and bumps Gen so the search index updates immediately.
func (s *Store) SetScope(p, scope string) (Page, error) {
	norm, err := NormalizeScope(scope)
	if err != nil {
		return Page{}, err
	}
	segs, err := ParsePage(p)
	if err != nil {
		return Page{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.reloadScopesIfChangedLocked(); err != nil {
		return Page{}, err
	}
	if _, err := s.must(segs); err != nil {
		return Page{}, err
	}
	key := dirOf(segs)
	for k := range s.scopes {
		if strings.EqualFold(k, key) {
			delete(s.scopes, k)
		}
	}
	if norm == ScopeLocal {
		s.scopes[key] = ScopeLocal
	}
	if err := s.saveScopesLocked(); err != nil {
		return Page{}, err
	}
	s.gen.Add(1)
	return s.page(segs)
}

// IsLocal reports whether a note path (or any ancestor, matched case-insensitively) is local-only via sidecar metadata
// or YAML frontmatter.
func (s *Store) IsLocal(p string) bool {
	segs, err := ParsePage(p)
	if err != nil {
		return false
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.isLocalLocked(dirOf(segs), segs, false)
}

// HasLocalSubtree reports whether path or any descendant page or folder under path is local-only via sidecar metadata
// or YAML frontmatter.
func (s *Store) HasLocalSubtree(p string) bool {
	segs, err := ParsePage(p)
	if err != nil {
		return false
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	target := dirOf(segs)
	if s.isLocalLocked(target, segs, false) {
		return true
	}
	for k, v := range s.scopes {
		if v == ScopeLocal && isPrefixFold(k, target) {
			return true
		}
	}
	all, err := s.pages(false)
	if err != nil {
		return true // fail closed if the notes tree cannot be scanned
	}
	for _, ps := range all {
		if !isPrefixFold(dirOf(ps), target) {
			continue
		}
		if text, rerr := s.readText(ps); rerr == nil && HasLocalFrontmatter(text) {
			return true
		}
	}
	return false
}

// LocalPaths returns all note paths marked local-only via sidecar scopes or YAML frontmatter
// (used to keep shared graph exports and agent subtree checks clean).
func (s *Store) LocalPaths() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	_ = s.reloadScopesIfChangedLocked()
	seen := make(map[string]bool, len(s.scopes))
	out := make([]string, 0, len(s.scopes))
	for p, v := range s.scopes {
		low := strings.ToLower(p)
		if v == ScopeLocal && !seen[low] {
			seen[low] = true
			out = append(out, p)
		}
	}
	all, err := s.pages(false)
	if err != nil {
		return out
	}
	for _, segs := range all {
		p := dirOf(segs)
		low := strings.ToLower(p)
		if !seen[low] && s.isLocalLocked(p, segs, true) {
			seen[low] = true
			out = append(out, p)
		}
	}
	return out
}

const maxLocalNoteBytes = 128 << 10

// LocalNoteText holds path, title, and bounded body text for one local-only note (used by PrivacyGuard).
type LocalNoteText struct {
	Path  string
	Title string
	Text  string
}

// LocalNoteTexts returns bounded titles and bodies of local-only notes, capped by maxFiles and maxTotalBytes.
func (s *Store) LocalNoteTexts(maxFiles, maxTotalBytes int) ([]LocalNoteText, error) {
	if maxFiles <= 0 {
		maxFiles = 200
	}
	if maxTotalBytes <= 0 {
		maxTotalBytes = 4 << 20
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.reloadScopesIfChangedLocked(); err != nil {
		return nil, err
	}
	all, err := s.pages(false)
	if err != nil {
		return nil, err
	}
	var out []LocalNoteText
	totalBytes := 0
	for _, segs := range all {
		if len(out) >= maxFiles || totalBytes >= maxTotalBytes {
			break
		}
		p := dirOf(segs)
		if !s.isLocalLocked(p, segs, true) {
			continue
		}
		text, err := s.readText(segs)
		if err != nil {
			continue
		}
		rem := min(maxLocalNoteBytes, maxTotalBytes-totalBytes)
		text = clipUTF8Bytes(text, rem)
		totalBytes += len(text)
		out = append(out, LocalNoteText{Path: p, Title: segs[len(segs)-1], Text: text})
	}
	return out, nil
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
