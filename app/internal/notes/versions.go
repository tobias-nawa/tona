// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package notes

import (
	"fmt"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"
)

// Versions of a page are files in the hidden folder, mirroring the tree: the versions of Dir/Page are
// versions/Dir/Page~/<id>.md, the versions of its child pages are in versions/Dir/Page/. "~" is not allowed in a
// page name, so the two never meet. A rename or move moves both folders along.

var versionID = regexp.MustCompile(`^[0-9]{19}$`)

// A version written while the page was local (sidecar scope, local ancestor, or local frontmatter) gets an empty
// <id>.local marker next to it. Paired devices filter on it, so the history stays hidden after the page becomes shared.

// Version is one saved state of a page.
type Version struct {
	ID    string    `json:"id"`
	Time  time.Time `json:"time"`
	Size  int64     `json:"size"`
	Local bool      `json:"-"`
}

func vkids(segs []string) string { return histVersion + "/" + dirOf(segs) }
func vpage(segs []string) string { return vkids(segs) + "~" }

const versionLocalSuffix = ".local"

func (s *Store) versionLocal(segs []string, id string) bool {
	_, err := s.lstat(vpage(segs) + "/" + id + versionLocalSuffix)
	return err == nil
}

func (s *Store) markVersionLocal(segs []string, id string) error {
	return s.writeFile(vpage(segs)+"/"+id+versionLocalSuffix, nil)
}

// versionIDs lists the ids of a page, oldest first.
func (s *Store) versionIDs(segs []string) []string {
	entries, err := s.readDir(vpage(segs))
	if err != nil {
		return nil
	}
	var ids []string
	for _, e := range entries {
		if id, ok := strings.CutSuffix(e.Name(), ".md"); ok && versionID.MatchString(id) && e.Type().IsRegular() {
			ids = append(ids, id)
		}
	}
	slices.Sort(ids)
	return ids
}

func (s *Store) readVersion(segs []string, id string) (string, error) {
	if !versionID.MatchString(id) {
		return "", ErrNotFound
	}
	data, err := s.readFile(vpage(segs) + "/" + id + ".md")
	if err != nil {
		return "", ErrNotFound
	}
	return string(data), nil
}

// addVersion saves text as the newest version and returns its id. When the newest version already has this text, it
// returns that id.
func (s *Store) addVersion(segs []string, text string) (string, error) {
	ids := s.versionIDs(segs)
	local := HasLocalFrontmatter(text) || s.isLocalLocked(dirOf(segs), segs, false)
	if n := len(ids); n > 0 {
		if last, err := s.readVersion(segs, ids[n-1]); err == nil && last == text {
			return ids[n-1], nil
		}
	}
	if err := s.mkdirAll(vpage(segs)); err != nil {
		return "", err
	}
	stamp := s.now().UnixNano()
	if n := len(ids); n > 0 {
		if prev, _ := strconv.ParseInt(ids[n-1], 10, 64); stamp <= prev {
			stamp = prev + 1
		}
	}
	id := fmt.Sprintf("%019d", stamp)
	if err := s.writeFile(vpage(segs)+"/"+id+".md", []byte(text)); err != nil {
		return "", err
	}
	if local {
		if err := s.markVersionLocal(segs, id); err != nil {
			_ = s.root.Remove(vpage(segs) + "/" + id + ".md")
			return "", err
		}
	}
	for len(ids)+1 > MaxVersions {
		_ = s.root.Remove(vpage(segs) + "/" + ids[0] + ".md")
		_ = s.root.Remove(vpage(segs) + "/" + ids[0] + versionLocalSuffix)
		ids = ids[1:]
	}
	delete(s.syncCache, dirOf(segs))
	return id, nil
}

// Versions lists the saved states of a page, newest first.
func (s *Store) Versions(p string) ([]Version, error) {
	segs, err := ParsePage(p)
	if err != nil {
		return nil, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, err := s.must(segs); err != nil {
		return nil, err
	}
	ids := s.versionIDs(segs)
	out := make([]Version, 0, len(ids))
	for i := len(ids) - 1; i >= 0; i-- {
		v := Version{ID: ids[i], Local: s.versionLocal(segs, ids[i])}
		ns, _ := strconv.ParseInt(ids[i], 10, 64)
		v.Time = time.Unix(0, ns).UTC()
		if info, err := s.lstat(vpage(segs) + "/" + ids[i] + ".md"); err == nil {
			v.Size = info.Size()
		}
		out = append(out, v)
	}
	return out, nil
}

// Version reads the text of one saved state.
func (s *Store) Version(p, id string) (string, error) {
	segs, err := ParsePage(p)
	if err != nil {
		return "", err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.readVersion(segs, id)
}

// VersionIsLocal reports whether a version was written while the page was local.
func (s *Store) VersionIsLocal(p, id string) bool {
	segs, err := ParsePage(p)
	if err != nil || !versionID.MatchString(id) {
		return false
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.versionLocal(segs, id)
}
