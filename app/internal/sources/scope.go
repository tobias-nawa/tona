// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package sources

import "strings"

// Scope values for per-source isolation (#606).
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

// IsLocal reports whether a source is isolated to its ScopeOwner.
func (src Source) IsLocal() bool { return src.Scope == ScopeLocal }

// EffectiveScope returns "local" or "shared".
func (src Source) EffectiveScope() string {
	if src.Scope == ScopeLocal {
		return ScopeLocal
	}
	return ScopeShared
}

// VisibleTo reports whether a source may be seen from the given owner (chat id or note path).
func (src Source) VisibleTo(owner string) bool {
	if !src.IsLocal() {
		return true
	}
	owner = strings.TrimSpace(owner)
	return owner != "" && src.ScopeOwner == owner
}

func matchesScopeFilter(src Source, f Filter) bool {
	if f.SharedOnly {
		return !src.IsLocal()
	}
	if strings.TrimSpace(f.VisibleTo) != "" {
		return src.VisibleTo(f.VisibleTo)
	}
	return true
}

// SetScope updates a source's scope ("shared" or "local") and optional owner, updating the search index.
func (s *Store) SetScope(id, scope, owner string) (Source, error) {
	norm, err := NormalizeScope(scope)
	if err != nil {
		return Source{}, err
	}
	s.mu.Lock()
	src, err := s.meta(id)
	if err != nil {
		s.mu.Unlock()
		return Source{}, err
	}
	if norm == ScopeLocal {
		src.Scope = ScopeLocal
		if cleaned := strings.TrimSpace(owner); cleaned != "" {
			src.ScopeOwner = cleaned
		}
	} else {
		src.Scope = ScopeShared
		src.ScopeOwner = ""
	}
	if err := s.saveMeta(src); err != nil {
		s.mu.Unlock()
		return Source{}, err
	}
	idx := s.Index
	var text string
	if norm == ScopeShared && src.HasText && idx != nil {
		text, _ = s.readText(id)
	}
	s.mu.Unlock()

	if idx != nil {
		if norm == ScopeLocal {
			_ = idx.Purge(id)
		} else if src.HasText {
			_ = idx.Put(id, src.Name, text)
		}
	}
	return src, nil
}

// LocalNames returns IDs and display names of local-only sources (used to keep shared exports clean).
func (s *Store) LocalNames() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	var out []string
	for _, src := range s.metas {
		if src.IsLocal() {
			out = append(out, src.ID, src.Name)
		}
	}
	return out
}

// Gen returns a revision counter bumped on source writes, scope updates, and deletes.
func (s *Store) Gen() uint64 { return s.gen.Load() }

// PeekText returns the text version without recording a use timestamp (for background indexing).
func (s *Store) PeekText(id string) (string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	src, err := s.meta(id)
	if err != nil {
		return "", err
	}
	if !src.HasText {
		return "", ErrNotFound
	}
	return s.readText(id)
}
