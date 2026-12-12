// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package notes

import (
	"strconv"
	"time"
)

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

// Gen changes with every operation of the journal or scope metadata, including writes from another process.
func (s *Store) Gen() uint64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	_ = s.reloadJournalIfChangedLocked()
	_ = s.reloadScopesIfChangedLocked()
	return s.gen.Load()
}

// SyncPageInfo holds metadata for one shared note page used by the delta sync protocol.
type SyncPageInfo struct {
	Path         string
	ContentRev   string
	VersionCount int
	ModTime      time.Time
}

// SyncPages lists all non-local regular pages with their content revision hash, version count, and modification time.
// Unchanged files are served from an in-memory (size, mtime_ns) cache to avoid re-hashing every note on each sync.
func (s *Store) SyncPages() ([]SyncPageInfo, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	all, err := s.pages(false)
	if err != nil {
		return nil, err
	}
	seen := make(map[string]syncPageCacheEntry, len(all))
	out := make([]SyncPageInfo, 0, len(all))
	for _, segs := range all {
		p := dirOf(segs)
		if s.isLocalLocked(p, segs, true) {
			continue
		}
		info, err := s.lstat(fileOf(segs))
		if err != nil {
			continue
		}
		size, modNano := info.Size(), info.ModTime().UnixNano()
		ce, hit := s.syncCache[p]
		if !hit || ce.size != size || ce.modNano != modNano {
			text, err := s.readText(segs)
			if err != nil {
				continue
			}
			ce = syncPageCacheEntry{
				size:         size,
				modNano:      modNano,
				contentRev:   rev(text),
				versionCount: len(s.versionIDs(segs)),
			}
		}
		seen[p] = ce
		out = append(out, SyncPageInfo{
			Path:         p,
			ContentRev:   ce.contentRev,
			VersionCount: ce.versionCount,
			ModTime:      info.ModTime().UTC(),
		})
	}
	s.syncCache = seen
	return out, nil
}

// PageSyncInfo returns sync metadata for one page and reports whether the page is local-only.
func (s *Store) PageSyncInfo(p string) (SyncPageInfo, bool, error) {
	segs, err := ParsePage(p)
	if err != nil {
		return SyncPageInfo{}, false, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	file, err := s.must(segs)
	if err != nil {
		return SyncPageInfo{}, false, err
	}
	var text string
	var mod time.Time
	if file {
		if text, err = s.readText(segs); err != nil {
			return SyncPageInfo{}, false, err
		}
		if info, err := s.lstat(fileOf(segs)); err == nil {
			mod = info.ModTime().UTC()
		}
	}
	if mod.IsZero() {
		mod = s.now().UTC()
	}
	canonical := dirOf(segs)
	isLocal := s.effectiveScopeLocked(canonical, segs, text) == ScopeLocal
	return SyncPageInfo{
		Path:         canonical,
		ContentRev:   rev(text),
		VersionCount: len(s.versionIDs(segs)),
		ModTime:      mod,
	}, isLocal, nil
}
