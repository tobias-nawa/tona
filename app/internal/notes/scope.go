// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package notes

import (
	"encoding/json"
	"errors"
	"os"
	"strings"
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
	data, err := s.readFile(scopesFile)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	var m map[string]string
	if err := json.Unmarshal(data, &m); err != nil {
		return nil // ignore corrupt sidecar rather than blocking notes open
	}
	for k, v := range m {
		if v == ScopeLocal {
			s.scopes[k] = ScopeLocal
		}
	}
	return nil
}

func (s *Store) saveScopesLocked() error {
	data, err := json.MarshalIndent(s.scopes, "", "  ")
	if err != nil {
		return err
	}
	return s.writeFile(scopesFile, data)
}

// hasLocalFrontmatter reports whether a Markdown page opens with YAML frontmatter declaring `scope: local`.
func hasLocalFrontmatter(text string) bool {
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
			if strings.EqualFold(strings.TrimSpace(k), "scope") && strings.EqualFold(strings.TrimSpace(v), ScopeLocal) {
				return true
			}
		}
	}
	return false
}

func (s *Store) effectiveScopeLocked(p, text string) string {
	if s.scopes[p] == ScopeLocal || hasLocalFrontmatter(text) {
		return ScopeLocal
	}
	return ScopeShared
}

func (s *Store) isLocalLocked(p string, segs []string, hasFile bool) bool {
	if s.scopes[p] == ScopeLocal {
		return true
	}
	if !hasFile {
		return false
	}
	text, err := s.readText(segs)
	return err == nil && hasLocalFrontmatter(text)
}

func (s *Store) remapScopesLocked(from, to string) {
	changed := false
	next := make(map[string]string, len(s.scopes))
	for k, v := range s.scopes {
		if isPrefix(k, from) {
			next[to+k[len(from):]] = v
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
	if _, err := s.must(segs); err != nil {
		return Page{}, err
	}
	key := dirOf(segs)
	if norm == ScopeLocal {
		s.scopes[key] = ScopeLocal
	} else {
		delete(s.scopes, key)
	}
	if err := s.saveScopesLocked(); err != nil {
		return Page{}, err
	}
	s.gen.Add(1)
	return s.page(segs)
}

// LocalPaths returns all note paths marked local-only (used to keep shared graph exports clean).
func (s *Store) LocalPaths() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]string, 0, len(s.scopes))
	for p, v := range s.scopes {
		if v == ScopeLocal {
			out = append(out, p)
		}
	}
	return out
}
