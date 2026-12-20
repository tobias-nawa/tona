// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package notes

import (
	"strings"
	"unicode/utf8"

	"github.com/tobias-nawa/tona/app/internal/mdplain"
)

// Hit is one page that matches a search.
type Hit struct {
	Path    string `json:"path"`
	Snippet string `json:"snippet"`
}

const snippetRunes = 160

// Search finds pages whose name or text contains the query, without regard to case, in tree order. Meaning-based
// search comes with the index of #48.
func (s *Store) Search(query string, limit int) ([]Hit, error) {
	q := strings.ToLower(strings.TrimSpace(query))
	if q == "" || utf8.RuneCountInString(q) > MaxNameRunes {
		return nil, ErrInvalid
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	all, err := s.pages(false)
	if err != nil {
		return nil, err
	}
	var out []Hit
	for _, segs := range all {
		if len(out) >= limit {
			break
		}
		p := dirOf(segs)
		if s.isLocalLocked(p, segs, true) {
			continue
		}
		text, err := s.readText(segs)
		if err != nil {
			continue
		}
		if h, ok := match(p, text, q); ok {
			out = append(out, h)
		}
	}
	return out, nil
}

func match(path, text, q string) (Hit, bool) {
	lower := strings.ToLower(text)
	i := strings.Index(lower, q)
	if i < 0 {
		if strings.Contains(strings.ToLower(path), q) {
			return Hit{Path: path, Snippet: snippet(text, 0)}, true
		}
		return Hit{}, false
	}
	// ToLower can change byte lengths; the offset is used on the original only when both have the same length
	if len(lower) != len(text) {
		i = 0
	}
	return Hit{Path: path, Snippet: snippet(text, i)}, true
}

// snippet returns about snippetRunes runes of text around byte offset i, on one line.
func snippet(text string, i int) string {
	start := max(0, i-snippetRunes/4)
	for start > 0 && !utf8.RuneStart(text[start]) {
		start--
	}
	// A cut can fall inside a marker pair, so the window is a little longer and the stripped text is cut again.
	r := []rune(text[start:])
	if len(r) > 2*snippetRunes {
		r = r[:2*snippetRunes]
	}
	r = []rune(mdplain.Strip(string(r)))
	if len(r) > snippetRunes {
		r = r[:snippetRunes]
	}
	return strings.Join(strings.Fields(string(r)), " ")
}

// Subtree counts the pages at and below a path and the bytes of their text, for a question before a delete.
func (s *Store) Subtree(p string) (pages, bytes int, err error) {
	segs, err := ParsePage(p)
	if err != nil {
		return 0, 0, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, err := s.must(segs); err != nil {
		return 0, 0, err
	}
	all, err := s.pages(true)
	if err != nil {
		return 0, 0, err
	}
	for _, a := range all {
		if !isPrefix(dirOf(a), dirOf(segs)) {
			continue
		}
		pages++
		if info, err := s.lstat(fileOf(a)); err == nil {
			bytes += int(info.Size())
		}
	}
	return pages, bytes, nil
}

// Tree paths as a flat list, for the model: at most limit pages.
func (s *Store) Paths(limit int) ([]string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	all, err := s.pages(true)
	if err != nil {
		return nil, err
	}
	var out []string
	for _, a := range all {
		if len(out) >= limit {
			break
		}
		out = append(out, dirOf(a))
	}
	return out, nil
}

// VisiblePaths lists at most limit shared page paths plus openPage (if non-empty),
// hiding all other local-only pages (both sidecar-scoped and frontmatter-scoped).
func (s *Store) VisiblePaths(openPage string, limit int) ([]string, error) {
	openKey := ""
	if segs, err := ParsePage(openPage); err == nil {
		openKey = dirOf(segs)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	all, err := s.pages(true)
	if err != nil {
		return nil, err
	}
	var out []string
	for _, segs := range all {
		if len(out) >= limit {
			break
		}
		p := dirOf(segs)
		if p != openKey && s.isLocalLocked(p, segs, true) {
			continue
		}
		out = append(out, p)
	}
	return out, nil
}

// SharedPaths lists at most limit shared page paths, excluding all local-only pages.
func (s *Store) SharedPaths(limit int) ([]string, error) {
	return s.VisiblePaths("", limit)
}
