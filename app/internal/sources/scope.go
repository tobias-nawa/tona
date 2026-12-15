// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package sources

import (
	"context"
	"io"
	"os"
	"path/filepath"
	"strings"
)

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

type addRequest struct {
	name, kind, origin string
	r                  io.Reader
	scope, owner       string
}

// AddOptions configures an atomic scoped source upload via AddScopedContext.
type AddOptions struct {
	Name       string
	Kind       string
	Origin     string
	Scope      string
	ScopeOwner string
}

// AddScoped stores an upload with an initial scope ("shared" or "local") and optional owner atomically,
// so a local source is never visible as shared or indexed in shared search.
func (s *Store) AddScoped(name, kind, origin string, r io.Reader, scope, owner string) (Source, error) {
	return s.addWithScope(context.Background(), addRequest{
		name: name, kind: kind, origin: origin, r: r, scope: scope, owner: owner,
	})
}

// AddScopedContext stores an upload with request context and an initial scope ("shared" or "local") atomically,
// so a local source is never visible as shared or indexed in shared search.
func (s *Store) AddScopedContext(ctx context.Context, opts AddOptions, r io.Reader) (Source, error) {
	return s.addWithScope(ctx, addRequest{
		name: opts.Name, kind: opts.Kind, origin: opts.Origin, r: r, scope: opts.Scope, owner: opts.ScopeOwner,
	})
}

func normalizeInitialScope(rawScope, rawOwner string) (string, string, error) {
	if strings.TrimSpace(rawScope) == "" {
		return "", "", nil
	}
	norm, err := NormalizeScope(rawScope)
	if err != nil {
		return "", "", err
	}
	if norm == ScopeLocal {
		return ScopeLocal, strings.TrimSpace(rawOwner), nil
	}
	return "", "", nil
}

func readUploadBytes(r io.Reader) ([]byte, error) {
	data, err := io.ReadAll(io.LimitReader(r, MaxFileBytes+1))
	if err != nil {
		return nil, err
	}
	if len(data) > MaxFileBytes {
		return nil, ErrTooLarge
	}
	return data, nil
}

func (s *Store) addWithScope(ctx context.Context, req addRequest) (Source, error) {
	scope, owner, err := normalizeInitialScope(req.scope, req.owner)
	if err != nil {
		return Source{}, err
	}
	name, err := CleanName(req.name)
	if err != nil {
		return Source{}, err
	}
	s.mu.Lock()
	full := len(s.metas) >= s.max
	transcriber, parser := s.Transcriber, s.Parser
	s.mu.Unlock()
	if full {
		return Source{}, ErrFull
	}
	data, err := readUploadBytes(req.r)
	if err != nil {
		return Source{}, err
	}
	id, err := newID()
	if err != nil {
		return Source{}, err
	}
	text, pages, hasText, err := extractSourceText(ctx, name, data, transcriber, parser)
	if err != nil {
		return Source{}, err
	}
	if err := s.writeFiles(id, data, text, hasText); err != nil {
		_ = os.RemoveAll(filepath.Join(s.dir, id))
		return Source{}, err
	}
	draft := Source{
		ID: id, Name: name, Kind: req.kind, Origin: req.origin, Size: int64(len(data)),
		Pages: pages, HasText: hasText, Scope: scope, ScopeOwner: owner,
	}
	src, idx, err := s.commitAdded(draft)
	if err != nil {
		_ = os.RemoveAll(filepath.Join(s.dir, id))
		return Source{}, err
	}
	if hasText && idx != nil && !src.IsLocal() {
		_ = idx.Put(id, name, text) // the index catches up later (#48); a failure does not lose the source
	}
	return src, nil
}
