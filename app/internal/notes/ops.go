// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package notes

import (
	"slices"
	"strings"
)

// freeName refuses a name that a sibling already has; names compare after Unicode NFC normalization and without case,
// so pages never collide across Linux, macOS, and Windows filesystems. except is the page that is being renamed.
func (s *Store) freeName(parent []string, name, except string) error {
	kids, err := s.children(parent)
	if err != nil {
		return err
	}
	for _, c := range kids {
		if c.name != except && equalFoldNFC(c.name, name) {
			return ErrExists
		}
	}
	return nil
}

func (s *Store) checkRoom(depth int) error {
	if depth > MaxDepth {
		return ErrInvalid
	}
	all, err := s.pages(true)
	if err != nil {
		return err
	}
	if len(all) >= MaxPages {
		return ErrTooLarge
	}
	return nil
}

// Create makes a page below parent ("" for the top level) and returns it.
func (s *Store) Create(parent, name, text string) (Page, error) {
	return s.CreateScopedAs(Actor{}, parent, name, text, ScopeShared)
}

// CreateScoped makes a page below parent with an initial scope ("shared" or "local") recorded before the file is created.
func (s *Store) CreateScoped(parent, name, text, scope string) (Page, error) {
	return s.CreateScopedAs(Actor{}, parent, name, text, scope)
}

// CreateAs is Create made by an actor.
func (s *Store) CreateAs(a Actor, parent, name, text string) (Page, error) {
	return s.CreateScopedAs(a, parent, name, text, ScopeShared)
}

func (s *Store) markLocalScopeForCreateLocked(key, normScope string) (bool, error) {
	if normScope != ScopeLocal {
		return false, nil
	}
	if err := s.reloadScopesIfChangedLocked(); err != nil {
		return false, err
	}
	if s.scopes[key] == ScopeLocal {
		return false, nil
	}
	s.scopes[key] = ScopeLocal
	if err := s.saveScopesLocked(); err != nil {
		delete(s.scopes, key)
		return false, err
	}
	return true, nil
}

func (s *Store) rollbackLocalScopeLocked(key string, added bool) {
	if !added {
		return
	}
	delete(s.scopes, key)
	_ = s.saveScopesLocked()
}

// CreateScopedAs creates a page with an atomic initial scope so local notes never appear shared to indexers or sync.
func (s *Store) CreateScopedAs(a Actor, parent, name, text, scope string) (Page, error) {
	normScope, err := NormalizeScope(scope)
	if err != nil {
		return Page{}, err
	}
	name, err = CleanName(name)
	if err != nil {
		return Page{}, err
	}
	if err := CleanText(text); err != nil {
		return Page{}, err
	}
	ps, err := ParsePath(parent)
	if err != nil {
		return Page{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	segs := append(slices.Clone(ps), name)
	if err := s.prepareCreateLocked(ps, segs, name); err != nil {
		return Page{}, err
	}
	key := dirOf(segs)
	addedLocalScope, err := s.markLocalScopeForCreateLocked(key, normScope)
	if err != nil {
		return Page{}, err
	}
	if err := s.writeFileNew(fileOf(segs), []byte(text)); err != nil {
		s.rollbackLocalScopeLocked(key, addedLocalScope)
		return Page{}, err
	}
	id, err := s.addVersion(segs, text)
	if err != nil {
		return Page{}, err
	}
	if _, err := s.record(a, Entry{Op: "create", Path: key, After: id}); err != nil {
		return Page{}, err
	}
	return s.page(segs)
}

func (s *Store) prepareCreateLocked(ps, segs []string, name string) error {
	if err := s.checkRoom(len(segs)); err != nil {
		return err
	}
	if len(ps) > 0 {
		if _, err := s.must(ps); err != nil {
			return err
		}
	}
	if err := s.freeName(ps, name, ""); err != nil {
		return err
	}
	s.dropStaleVersions(segs)
	if len(ps) > 0 {
		return s.mkdirAll(dirOf(ps))
	}
	return nil
}

// dropStaleVersions removes history left under a free path, so a new page never inherits the versions of an
// earlier page that may have been local.
func (s *Store) dropStaleVersions(segs []string) {
	_ = s.root.RemoveAll(vpage(segs))
	if !s.isDir(dirOf(segs)) {
		_ = s.root.RemoveAll(vkids(segs))
	}
}

// CreatePathAs creates a page at full path pagePath, creating any missing parent folders safely under the notes root.
func (s *Store) CreatePathAs(a Actor, pagePath, text string) (Page, error) {
	segs, err := ParsePage(pagePath)
	if err != nil {
		return Page{}, err
	}
	if err := CleanText(text); err != nil {
		return Page{}, err
	}
	ps := segs[:len(segs)-1]
	name := segs[len(segs)-1]
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.checkRoom(len(segs)); err != nil {
		return Page{}, err
	}
	if err := s.checkParentDirsFree(ps); err != nil {
		return Page{}, err
	}
	if err := s.freeName(ps, name, ""); err != nil {
		return Page{}, err
	}
	if len(ps) > 0 {
		if err := s.mkdirAll(dirOf(ps)); err != nil {
			return Page{}, err
		}
	}
	s.dropStaleVersions(segs)
	if err := s.writeFileNew(fileOf(segs), []byte(text)); err != nil {
		return Page{}, err
	}
	id, err := s.addVersion(segs, text)
	if err != nil {
		return Page{}, err
	}
	if _, err := s.record(a, Entry{Op: "create", Path: dirOf(segs), After: id}); err != nil {
		return Page{}, err
	}
	return s.page(segs)
}

// checkParentDirsFree refuses a parent folder whose name differs from an existing sibling only in case or NFC form. The
// comparison runs here, on the listed names, and never through the file system: a case-insensitive volume (macOS,
// Windows) would find "Projects" for "projects" and let the folder through, a case-sensitive one would not.
func (s *Store) checkParentDirsFree(ps []string) error {
	for i := range ps {
		kids, err := s.children(ps[:i])
		if err != nil {
			return err
		}
		exact := false
		for _, c := range kids {
			exact = exact || c.name == ps[i]
		}
		if exact {
			continue
		}
		if err := s.freeName(ps[:i], ps[i], ""); err != nil {
			return err
		}
	}
	return nil
}

// Save replaces the text of a page. rev is the Rev the caller read; another value means the page changed meanwhile.
func (s *Store) Save(p, text, expect string) (Page, error) {
	return s.SaveAs(Actor{}, p, text, expect)
}

// SaveAs is Save made by an actor.
func (s *Store) SaveAs(a Actor, p, text, expect string) (Page, error) {
	segs, err := ParsePage(p)
	if err != nil {
		return Page{}, err
	}
	if err := CleanText(text); err != nil {
		return Page{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	cur, err := s.page(segs)
	if err != nil {
		return Page{}, err
	}
	if cur.Rev != expect {
		return Page{}, ErrChanged
	}
	if err := s.saveLocked(a, segs, cur, text, true); err != nil {
		return Page{}, err
	}
	return s.page(segs)
}

// saveLocked writes text over cur and journals it. A page that has no version yet gets its present text as the first
// one, so that undo has something to go back to.
func (s *Store) saveLocked(a Actor, segs []string, cur Page, text string, journal bool) error {
	if cur.Text == text && !cur.Virtual {
		return nil
	}
	before := ""
	if !cur.Virtual {
		var err error
		if before, err = s.addVersion(segs, cur.Text); err != nil {
			return err
		}
	}
	if err := s.writeFile(fileOf(segs), []byte(text)); err != nil {
		return err
	}
	after, err := s.addVersion(segs, text)
	if err != nil {
		return err
	}
	if !journal {
		return nil
	}
	_, err = s.record(a, Entry{Op: "save", Path: dirOf(segs), Before: before, After: after})
	return err
}

// RestoreVersion saves an old version as the newest state of the page.
func (s *Store) RestoreVersion(p, id string) (Page, error) {
	segs, err := ParsePage(p)
	if err != nil {
		return Page{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	text, err := s.readVersion(segs, id)
	if err != nil {
		return Page{}, err
	}
	cur, err := s.page(segs)
	if err != nil {
		return Page{}, err
	}
	if err := s.saveLocked(Actor{}, segs, cur, text, true); err != nil {
		return Page{}, err
	}
	return s.page(segs)
}

// Rename gives a page a new name; links to it and below it are rewritten.
func (s *Store) Rename(p, name string) (string, error) {
	return s.RenameAs(Actor{}, p, name)
}

// RenameAs is Rename made by an actor.
func (s *Store) RenameAs(a Actor, p, name string) (string, error) {
	segs, err := ParsePage(p)
	if err != nil {
		return "", err
	}
	cleanName, err := CleanName(name)
	if err != nil {
		return "", err
	}
	to := append(slices.Clone(segs[:len(segs)-1]), cleanName)
	return s.moveTo(a, "rename", segs, to)
}

// Move puts a page below another one ("" for the top level), keeping its name.
func (s *Store) Move(p, parent string) (string, error) {
	return s.MoveAs(Actor{}, p, parent)
}

// MoveAs is Move made by an actor.
func (s *Store) MoveAs(a Actor, p, parent string) (string, error) {
	segs, err := ParsePage(p)
	if err != nil {
		return "", err
	}
	ps, err := ParsePath(parent)
	if err != nil {
		return "", err
	}
	return s.moveTo(a, "move", segs, append(slices.Clone(ps), segs[len(segs)-1]))
}

func (s *Store) moveTo(a Actor, op string, from, to []string) (string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	n, err := s.check(from, to)
	if err != nil {
		return "", err
	}
	if err := s.relocate(from, to); err != nil {
		return "", err
	}
	_, err = s.record(a, Entry{Op: op, Path: dirOf(from), To: dirOf(to), Pages: n})
	return dirOf(to), err
}

// check says whether from may become to, and how many pages are in that subtree.
func (s *Store) check(from, to []string) (int, error) {
	if _, err := s.must(from); err != nil {
		return 0, err
	}
	if isPrefix(dirOf(to), dirOf(from)) {
		return 0, ErrInvalid // into itself, or nothing to do
	}
	if len(to) > 1 {
		if _, err := s.must(to[:len(to)-1]); err != nil {
			return 0, err
		}
	}
	all, err := s.pages(true)
	if err != nil {
		return 0, err
	}
	n, deepest := 0, 0
	for _, a := range all {
		if isPrefix(dirOf(a), dirOf(from)) {
			n++
			deepest = max(deepest, len(a)-len(from))
		}
	}
	if len(to)+deepest > MaxDepth {
		return 0, ErrInvalid
	}
	except := ""
	if slices.Equal(from[:len(from)-1], to[:len(to)-1]) {
		except = from[len(from)-1]
	}
	return n, s.freeName(to[:len(to)-1], to[len(to)-1], except)
}

type noteRewrite struct {
	at   []string
	text string
}

// relocate moves a page with everything below it, its versions too, and rewrites every link that pointed into the
// moved pages or that leaves them (a relative link changes when its page changes folder). When the moved page or its
// destination parent is local-only, shared pages outside the moved subtree are not rewritten.
func (s *Store) relocate(from, to []string) error {
	fs, ts := dirOf(from), dirOf(to)
	wasLocal := s.isLocalLocked(fs, from, true)
	destLocal := wasLocal || (len(to) > 1 && s.isLocalLocked(dirOf(to[:len(to)-1]), to[:len(to)-1], true))
	rewrites, err := s.planRelocateRewrites(from, to, destLocal)
	if err != nil {
		return err
	}
	if len(to) > 1 {
		if err := s.mkdirAll(dirOf(to[:len(to)-1])); err != nil {
			return err
		}
	}
	pairs := [][2]string{{fileOf(from), fileOf(to)}, {dirOf(from), dirOf(to)}, {vpage(from), vpage(to)}, {vkids(from), vkids(to)}}
	for _, p := range pairs {
		if err := s.renameIf(p[0], p[1]); err != nil {
			return err
		}
	}
	for _, r := range rewrites {
		if err := s.writeFile(fileOf(r.at), []byte(r.text)); err != nil {
			return err
		}
		if _, err := s.addVersion(r.at, r.text); err != nil {
			return err
		}
	}
	s.remapScopesLocked(fs, ts)
	return s.preserveLocalScopeLocked(wasLocal, ts, to)
}

func (s *Store) planRelocateRewrites(from, to []string, destLocal bool) ([]noteRewrite, error) {
	fs, ts := dirOf(from), dirOf(to)
	mapPath := func(p string) string {
		if isPrefix(p, fs) {
			return ts + p[len(fs):]
		}
		return p
	}
	all, err := s.pages(false)
	if err != nil {
		return nil, err
	}
	var rewrites []noteRewrite
	for _, segs := range all {
		segPath := dirOf(segs)
		if destLocal && !isPrefix(segPath, fs) && !s.isLocalLocked(segPath, segs, true) {
			continue
		}
		text, err := s.readText(segs)
		if err != nil {
			continue
		}
		at := strings.Split(mapPath(segPath), "/")
		out := RewriteLinks(text, func(dest string) (string, bool) { return rewriteDest(segs, at, dest, mapPath) })
		if out == text {
			continue
		}
		if len(out) > MaxNoteBytes {
			return nil, ErrTooLarge
		}
		rewrites = append(rewrites, noteRewrite{at, out})
	}
	return rewrites, nil
}

func (s *Store) preserveLocalScopeLocked(wasLocal bool, ts string, to []string) error {
	if !wasLocal || s.isLocalLocked(ts, to, true) {
		return nil
	}
	s.scopes[ts] = ScopeLocal
	return s.saveScopesLocked()
}

// rewriteDest returns the new destination for a link of the page that moves from `from` to `at`; ok is false when the
// old destination still points at the right page.
func rewriteDest(from, at []string, dest string, mapPath func(string) string) (string, bool) {
	t, ok := Resolve(from, dest)
	if !ok {
		return "", false
	}
	nt := mapPath(t)
	if r, ok := Resolve(at, dest); ok && r == nt {
		return "", false
	}
	_, suffix := splitSuffix(dest)
	return Relative(at, strings.Split(nt, "/")) + suffix, true
}
