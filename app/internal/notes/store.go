// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package notes

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// The hidden folder holds everything that is not a page: versions, deleted pages, the journal. Page names cannot
// start with a dot, so no page path reaches it.
const (
	hist        = ".tona-history"
	histVersion = hist + "/versions"
	histTrash   = hist + "/trash"
	journalFile = hist + "/journal.json"
	scopesFile  = hist + "/scopes.json"
)

// Node is one page of the tree. Virtual: a folder with child pages but no Page.md of its own.
type Node struct {
	Path     string `json:"path"`
	Name     string `json:"name"`
	Virtual  bool   `json:"virtual,omitempty"`
	Scope    string `json:"scope,omitempty"`
	Children []Node `json:"children"`
}

// Ref names a page.
type Ref struct {
	Path string `json:"path"`
	Name string `json:"name"`
}

// LinkInfo says where a link of a page points: Path is the page it names ("" for any other link), Exists whether
// that page exists.
type LinkInfo struct {
	Raw    string `json:"raw"`
	Path   string `json:"path"`
	Exists bool   `json:"exists"`
}

// Page is one page with what the editor shows next to it.
type Page struct {
	Path      string     `json:"path"`
	Name      string     `json:"name"`
	Text      string     `json:"text"`
	Rev       string     `json:"rev"`
	SyncRev   int64      `json:"sync_rev,omitempty"`
	Virtual   bool       `json:"virtual,omitempty"`
	Scope     string     `json:"scope,omitempty"`
	Links     []LinkInfo `json:"links"`
	Backlinks []Ref      `json:"backlinks"`
	// Edit is set when the newest change of this page was made by the chat, so that the page can say so.
	Edit *Edit `json:"edit,omitempty"`
}

// Edit names the chat task that made the newest change of a page.
type Edit struct {
	Task  string    `json:"task"`
	Label string    `json:"label"`
	Time  time.Time `json:"time"`
}

type idxEntry struct {
	size int64
	mod  time.Time
	refs []string
}

type fileStamp struct {
	exists  bool
	size    int64
	modNano int64
}

type syncPageCacheEntry struct {
	size         int64
	modNano      int64
	contentRev   string
	versionCount int
}

// Store is safe for concurrent use by one process.
type Store struct {
	mu          sync.Mutex
	dir         string
	root        *os.Root
	now         func() time.Time
	idx         map[string]idxEntry
	syncCache   map[string]syncPageCacheEntry
	scopes      map[string]string
	scopesStat  fileStamp
	journal     []Entry
	journalStat fileStamp
	gen         atomic.Uint64 // counts the changes that went through the journal, for the search index
	// Skipped names the entries of the folder the store ignores (links, odd names), at most 50.
	Skipped []string
}

// Open creates the folder (mode 0700) if needed. The folder itself must not be a symbolic link.
func Open(dir string) (*Store, error) {
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, fmt.Errorf("notes folder: %w", err)
	}
	info, err := os.Lstat(dir)
	if err != nil || !info.IsDir() {
		return nil, fmt.Errorf("notes folder %s must be a folder, not a link", dir)
	}
	root, err := os.OpenRoot(dir)
	if err != nil {
		return nil, fmt.Errorf("notes folder: %w", err)
	}
	ok := false
	defer func() {
		if !ok {
			_ = root.Close()
		}
	}()
	s := &Store{
		dir:       dir,
		root:      root,
		now:       func() time.Time { return time.Now().UTC() },
		idx:       map[string]idxEntry{},
		syncCache: map[string]syncPageCacheEntry{},
		scopes:    map[string]string{},
	}
	for _, d := range []string{histVersion, histTrash} {
		if err := s.mkdirAll(d); err != nil {
			return nil, fmt.Errorf("notes history: %w", err)
		}
	}
	if err := s.loadJournal(); err != nil {
		return nil, err
	}
	if err := s.loadScopes(); err != nil {
		return nil, err
	}
	ok = true
	return s, nil
}

// Close releases the folder.
func (s *Store) Close() error { return s.root.Close() }

func rev(text string) string {
	sum := sha256.Sum256([]byte(text))
	return hex.EncodeToString(sum[:8])
}

func fileOf(segs []string) string { return strings.Join(segs, "/") + ".md" }
func dirOf(segs []string) string  { return strings.Join(segs, "/") }

type child struct {
	name      string
	file, dir bool
}

// children lists the pages directly below a page (nil: the top level), sorted without case.
func (s *Store) children(segs []string) ([]child, error) {
	rel := "."
	if len(segs) > 0 {
		rel = dirOf(segs)
	}
	entries, err := s.readDir(rel)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	byName := map[string]*child{}
	for _, e := range entries {
		name, isFile, ok := s.classify(rel, e)
		if !ok {
			continue
		}
		c := byName[name]
		if c == nil {
			c = &child{name: name}
			byName[name] = c
		}
		c.file = c.file || isFile
		c.dir = c.dir || !isFile
	}
	out := make([]child, 0, len(byName))
	for _, c := range byName {
		out = append(out, *c)
	}
	slices.SortFunc(out, func(a, b child) int {
		if c := strings.Compare(strings.ToLower(a.name), strings.ToLower(b.name)); c != 0 {
			return c
		}
		return strings.Compare(a.name, b.name)
	})
	return out, nil
}

// classify says whether a directory entry is a page (Name.md) or a folder with a valid name; it notes links and odd
// names as skipped.
func (s *Store) classify(rel string, e fs.DirEntry) (name string, isFile, ok bool) {
	name, isFile = strings.CutSuffix(e.Name(), ".md")
	switch {
	case strings.HasPrefix(e.Name(), "."):
		return "", false, false
	case e.Type()&fs.ModeSymlink != 0:
		s.skip(rel + "/" + e.Name())
		return "", false, false
	case isFile && !e.Type().IsRegular(), !isFile && !e.IsDir():
		return "", false, false
	}
	if _, err := CleanName(name); err != nil {
		s.skip(rel + "/" + e.Name())
		return "", false, false
	}
	return name, isFile, true
}

func (s *Store) skip(name string) {
	if len(s.Skipped) < 50 && !slices.Contains(s.Skipped, name) {
		s.Skipped = append(s.Skipped, name)
	}
}

// Tree returns the whole page tree.
func (s *Store) Tree() ([]Node, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	count := 0
	return s.tree(nil, &count)
}

func (s *Store) tree(segs []string, count *int) ([]Node, error) {
	kids, err := s.children(segs)
	if err != nil || len(segs) >= MaxDepth {
		return []Node{}, err
	}
	out := make([]Node, 0, len(kids))
	for _, c := range kids {
		if *count >= MaxPages {
			break
		}
		*count++
		cs := append(slices.Clone(segs), c.name)
		p := dirOf(cs)
		n := Node{Path: p, Name: c.name, Virtual: !c.file}
		if s.isLocalLocked(p, cs, c.file) {
			n.Scope = ScopeLocal
		}
		if n.Children, err = s.tree(cs, count); err != nil {
			return nil, err
		}
		out = append(out, n)
	}
	return out, nil
}

// pages lists the path of every page that has a file, and every virtual one when withVirtual is set.
func (s *Store) pages(withVirtual bool) ([][]string, error) {
	var out [][]string
	var walk func(segs []string) error
	walk = func(segs []string) error {
		kids, err := s.children(segs)
		if err != nil || len(segs) >= MaxDepth {
			return err
		}
		for _, c := range kids {
			if len(out) >= MaxPages {
				return nil
			}
			cs := append(slices.Clone(segs), c.name)
			if c.file || withVirtual {
				out = append(out, cs)
			}
			if err := walk(cs); err != nil {
				return err
			}
		}
		return nil
	}
	return out, walk(nil)
}

// state tells whether a page has its file and its folder.
func (s *Store) state(segs []string) (file, dir bool, err error) {
	if file, err = s.exists(fileOf(segs)); err != nil {
		return false, false, err
	}
	dir = s.isDir(dirOf(segs))
	return file, dir, nil
}

func (s *Store) must(segs []string) (file bool, err error) {
	file, dir, err := s.state(segs)
	if err != nil {
		return false, err
	}
	if !file && !dir {
		return false, ErrNotFound
	}
	return file, nil
}

func (s *Store) readText(segs []string) (string, error) {
	data, err := s.readFile(fileOf(segs))
	if err != nil {
		return "", err
	}
	text := string(data)
	if CleanText(text) != nil {
		return "", ErrInvalid
	}
	return text, nil
}

// Page reads one page with its links and backlinks.
func (s *Store) Page(p string) (Page, error) {
	segs, err := ParsePage(p)
	if err != nil {
		return Page{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.page(segs)
}

// ReadSharedText reads the plain Markdown text of a non-virtual, non-local page directly under the notes root
// without walking the tree for links or backlinks.
func (s *Store) ReadSharedText(p string) (string, error) {
	segs, err := ParsePage(p)
	if err != nil {
		return "", err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	file, err := s.must(segs)
	if err != nil || !file {
		return "", ErrNotFound
	}
	text, err := s.readText(segs)
	if err != nil {
		return "", err
	}
	if s.effectiveScopeLocked(dirOf(segs), segs, text) == ScopeLocal {
		return "", ErrNotFound
	}
	return text, nil
}

func (s *Store) statStamp(rel string) (fileStamp, error) {
	info, err := s.lstat(rel)
	if errors.Is(err, os.ErrNotExist) {
		return fileStamp{}, nil
	}
	if err != nil {
		return fileStamp{}, err
	}
	return fileStamp{exists: true, size: info.Size(), modNano: info.ModTime().UnixNano()}, nil
}

func (s *Store) page(segs []string) (Page, error) {
	file, err := s.must(segs)
	if err != nil {
		return Page{}, err
	}
	pg := Page{Path: dirOf(segs), Name: segs[len(segs)-1], Virtual: !file}
	if file {
		if pg.Text, err = s.readText(segs); err != nil {
			return Page{}, err
		}
	}
	pg.Rev = rev(pg.Text)
	pg.Scope = s.effectiveScopeLocked(pg.Path, segs, pg.Text)
	pg.Links = s.linkInfo(segs, pg.Text)
	pg.Backlinks = s.backlinks(pg.Path, pg.Scope == ScopeLocal)
	pg.Edit = s.editOf(pg.Path)
	return pg, nil
}

// Links resolves the links of a text that is not saved yet, for the preview.
func (s *Store) Links(p, text string) ([]LinkInfo, error) {
	segs, err := ParsePage(p)
	if err != nil {
		return nil, err
	}
	if err := CleanText(text); err != nil {
		return nil, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.linkInfo(segs, text), nil
}

const maxLinkInfo = 500

func (s *Store) linkInfo(segs []string, text string) []LinkInfo {
	out := []LinkInfo{}
	seen := map[string]bool{}
	for _, l := range ScanLinks(text) {
		raw := text[l.Start:l.End]
		if seen[raw] || len(out) >= maxLinkInfo {
			continue
		}
		seen[raw] = true
		info := LinkInfo{Raw: raw}
		if t, ok := Resolve(segs, raw); ok {
			info.Path = t
			ts, _ := ParsePage(t)
			f, d, _ := s.state(ts)
			info.Exists = f || d
		}
		out = append(out, info)
	}
	return out
}

// backlinks lists the pages that link to target. The links of a page are read again only when its file changed.
// Local-only pages are omitted from backlinks of shared pages so local note titles never leak.
func (s *Store) backlinks(target string, targetLocal bool) []Ref {
	out := []Ref{}
	all, err := s.pages(false)
	if err != nil {
		return out
	}
	seen := map[string]idxEntry{}
	for _, segs := range all {
		p := dirOf(segs)
		info, err := s.lstat(fileOf(segs))
		if err != nil {
			continue
		}
		e, ok := s.idx[p]
		if !ok || e.size != info.Size() || !e.mod.Equal(info.ModTime()) {
			e = idxEntry{size: info.Size(), mod: info.ModTime()}
			if text, err := s.readText(segs); err == nil {
				e.refs = Refs(segs, text)
			}
		}
		seen[p] = e
		if p == target || !slices.Contains(e.refs, target) {
			continue
		}
		if !targetLocal && s.isLocalLocked(p, segs, true) {
			continue
		}
		out = append(out, Ref{Path: p, Name: segs[len(segs)-1]})
	}
	s.idx = seen
	return out
}

// SkippedNames lists the entries the store ignores, for the tree to say so.
func (s *Store) SkippedNames() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]string{}, s.Skipped...)
}
