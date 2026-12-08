// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package notes

import "strconv"

// Stamp says which state of a page the search index holds: the size and modification time of its file, read without
// opening it. Pages changed outside tona-app show up here too.
type Stamp struct {
	Path string
	Rev  string
}

// Stamps lists every page that has a file.
func (s *Store) Stamps() ([]Stamp, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	all, err := s.pages(false)
	if err != nil {
		return nil, err
	}
	out := make([]Stamp, 0, len(all))
	for _, segs := range all {
		p := dirOf(segs)
		if s.isLocalLocked(p, segs, true) {
			continue
		}
		info, err := s.lstat(fileOf(segs))
		if err != nil {
			continue
		}
		out = append(out, Stamp{Path: p, Rev: strconv.FormatInt(info.Size(), 10) + "-" + strconv.FormatInt(info.ModTime().UnixNano(), 10)})
	}
	return out, nil
}

// Text reads the text of one page.
func (s *Store) Text(p string) (string, error) {
	segs, err := ParsePage(p)
	if err != nil {
		return "", err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.readText(segs)
}

// Gen changes with every operation of the journal: create, save, rename, move, delete, undo and restore.
func (s *Store) Gen() uint64 { return s.gen.Load() }
