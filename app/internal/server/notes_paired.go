// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"errors"
	"net/http"
	"slices"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/notes"
)

func (s *api) filterSharedNoteTree(nodes []notes.Node) []notes.Node {
	out := make([]notes.Node, 0, len(nodes))
	for _, n := range nodes {
		if n.Scope == notes.ScopeLocal || s.cfg.Notes.IsLocal(n.Path) {
			continue
		}
		n.Children = s.filterSharedNoteTree(n.Children)
		if n.Virtual && len(n.Children) == 0 {
			continue
		}
		out = append(out, n)
	}
	return out
}

func collectNoteTreePaths(nodes []notes.Node, dst map[string]bool) {
	for _, n := range nodes {
		dst[strings.ToLower(n.Path)] = true
		collectNoteTreePaths(n.Children, dst)
	}
}

func (s *api) filterSharedSkippedNames(skipped []string, sharedTree []notes.Node) []string {
	if len(skipped) == 0 {
		return skipped
	}
	visible := make(map[string]bool)
	collectNoteTreePaths(sharedTree, visible)
	out := make([]string, 0, len(skipped))
	for _, raw := range skipped {
		if !s.skippedNameHiddenForPaired(raw, visible) {
			out = append(out, raw)
		}
	}
	return out
}

func (s *api) skippedNameHiddenForPaired(raw string, visible map[string]bool) bool {
	clean := strings.TrimPrefix(strings.TrimSpace(raw), "./")
	if clean == "" {
		return false
	}
	parts := strings.Split(clean, "/")
	if len(parts) > 1 {
		parent := strings.Join(parts[:len(parts)-1], "/")
		if !visible[strings.ToLower(parent)] || s.cfg.Notes.IsLocal(parent) {
			return true
		}
	}
	for i := 1; i <= len(parts); i++ {
		prefix := strings.Join(parts[:i], "/")
		if s.cfg.Notes.IsLocal(prefix) {
			return true
		}
		if i == len(parts) {
			if noExt, ok := strings.CutSuffix(prefix, ".md"); ok && s.cfg.Notes.IsLocal(noExt) {
				return true
			}
		}
	}
	return false
}

func (s *api) redactPairedNotePage(pg notes.Page) notes.Page {
	if len(pg.Backlinks) > 0 {
		shared := make([]notes.Ref, 0, len(pg.Backlinks))
		for _, b := range pg.Backlinks {
			if !s.cfg.Notes.IsLocal(b.Path) {
				shared = append(shared, b)
			}
		}
		pg.Backlinks = shared
	}
	if len(pg.Links) > 0 {
		links := make([]notes.LinkInfo, len(pg.Links))
		copy(links, pg.Links)
		for i := range links {
			if links[i].Path != "" && s.cfg.Notes.IsLocal(links[i].Path) {
				links[i].Exists = false
			}
		}
		pg.Links = links
	}
	return pg
}

func (s *api) rejectPairedLocalSubtree(w http.ResponseWriter, r *http.Request, path string) bool {
	if !isPairedDeviceRequest(r) {
		return false
	}
	if s.cfg.Notes.IsLocal(path) {
		noteError(w, notes.ErrNotFound)
		return true
	}
	if s.cfg.Notes.HasLocalSubtree(path) {
		writeError(w, http.StatusForbidden, "desktop_only", "This page can only be modified on the host desktop.")
		return true
	}
	return false
}

// virtualPageHasSharedChild reports whether a folder page holds at least one page a paired device may see. A folder
// whose children are all local answers 404, so its existence does not leak.
func (s *api) virtualPageHasSharedChild(path string) bool {
	tree, err := s.cfg.Notes.Tree()
	if err != nil {
		return false
	}
	return nodeHasSharedChild(s.filterSharedNoteTree(tree), path)
}

func nodeHasSharedChild(nodes []notes.Node, path string) bool {
	for _, n := range nodes {
		if strings.EqualFold(n.Path, path) {
			return len(n.Children) > 0
		}
		if nodeHasSharedChild(n.Children, path) {
			return true
		}
	}
	return false
}

// sharedSiblingExists reports whether the paired-visible tree has an entry called name directly below parent
// ("" for the top level). Names compare the way the store compares them.
func (s *api) sharedSiblingExists(parent, name string) bool {
	tree, err := s.cfg.Notes.Tree()
	if err != nil {
		return false
	}
	level := s.filterSharedNoteTree(tree)
	if parent != "" {
		segs, err := notes.ParsePath(parent)
		if err != nil {
			return false
		}
		for _, seg := range segs {
			i := slices.IndexFunc(level, func(n notes.Node) bool { return notes.NamesEqual(n.Name, seg) })
			if i < 0 {
				return false
			}
			level = level[i].Children
		}
	}
	return slices.ContainsFunc(level, func(n notes.Node) bool { return notes.NamesEqual(n.Name, name) })
}

// pairedNameErr hides a name collision with an entry the paired device cannot see. It answers as a path the device
// may not write (not found, as under a local parent), so create, rename, and move are no oracle for local names.
func (s *api) pairedNameErr(r *http.Request, err error, parent, name string) error {
	if !isPairedDeviceRequest(r) || !errors.Is(err, notes.ErrExists) {
		return err
	}
	if clean, cerr := notes.CleanName(name); cerr == nil {
		name = clean
	}
	if s.sharedSiblingExists(parent, name) {
		return err
	}
	return notes.ErrNotFound
}

// parentOfPath is the page path without its last segment ("" for a top-level page).
func parentOfPath(p string) string {
	i := strings.LastIndex(p, "/")
	if i < 0 {
		return ""
	}
	return p[:i]
}

func lastSegment(p string) string { return p[strings.LastIndex(p, "/")+1:] }
