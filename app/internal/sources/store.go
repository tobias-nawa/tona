// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Package sources keeps what the user uploaded (and, later, what the AI fetched): the original file, a text version
// in Markdown where one can be made, and where it came from. A delete is a purge: the folder of the source goes, and
// the search index is told to forget it.
package sources

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"time"
	"unicode/utf8"
)

// Limits. A source is a file on this PC, so they protect the disk and the page, not a network.
const (
	MaxFileBytes = 50 << 20 // one upload
	MaxSources   = 2000
	maxName      = 200
	maxTextBytes = 2 << 20 // a text version is cut here for the page and for search
	// ForgetDays is the one value of the setting "forget after days without use" (off is 0): decision of #66.
	ForgetDays = 90
	// SoonDays is how long before the forgetting a source shows under "Forgotten soon".
	SoonDays = 7
)

// Kinds: where a source came from. Fetched and web ones come with the fetching of #106.
const (
	Uploaded = "uploaded"
	Fetched  = "fetched"
	Web      = "web"
)

// Errors the server maps to answers.
var (
	ErrNotFound = errors.New("sources: no such source")
	ErrInvalid  = errors.New("sources: invalid input")
	ErrTooLarge = errors.New("sources: too large")
	ErrFull     = errors.New("sources: too many sources")
)

var idPattern = regexp.MustCompile(`^[0-9a-f]{32}$`)

// Use says where a source is used: a chat or a note. It is recorded by the chat and the notes, not by this package.
type Use struct {
	Kind  string `json:"kind"` // "chat" or "note"
	Ref   string `json:"ref"`  // chat id or note path
	Title string `json:"title"`
}

// Source is the metadata of one source, kept in meta.json next to its files.
type Source struct {
	ID         string    `json:"id"`
	Name       string    `json:"name"`
	Kind       string    `json:"kind"`
	Origin     string    `json:"origin"`
	Size       int64     `json:"size"`
	Pages      int       `json:"pages,omitempty"`
	Added      time.Time `json:"added"`
	LastUsed   time.Time `json:"last_used"`
	Keep       bool      `json:"keep"`
	HasText    bool      `json:"has_text"`
	Scope      string    `json:"scope,omitempty"`
	ScopeOwner string    `json:"scope_owner,omitempty"`
	UsedIn     []Use     `json:"used_in"`
}

// Index is where the search index of #48 plugs in. Put is called with the text version of a new source, Purge when
// a source is deleted or forgotten. Both are the only places the index learns about sources; with no index set they
// do nothing.
type Index interface {
	Put(id, name, text string) error
	Purge(id string) error
}

// TranscribeFunc transcribes an uploaded audio source into searchable text.
type TranscribeFunc func(ctx context.Context, filename, mime string, data []byte) (string, error)

// Store is the folder of all sources. The zero value is not usable; call Open.
type Store struct {
	mu          sync.Mutex
	dir         string
	Index       Index
	Transcriber TranscribeFunc
	max         int // most sources; MaxSources except in tests
	now         func() time.Time
	metas       map[string]Source
}

// Open creates the folder (mode 0700) and removes what an interrupted upload left behind.
func Open(dir string) (*Store, error) {
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, err
	}
	s := &Store{dir: dir, max: MaxSources, now: time.Now, metas: map[string]Source{}}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	for _, e := range entries {
		if !e.IsDir() || !idPattern.MatchString(e.Name()) {
			continue
		}
		if _, err := os.Stat(filepath.Join(dir, e.Name(), "meta.json")); err != nil {
			_ = os.RemoveAll(filepath.Join(dir, e.Name()))
			continue
		}
		if src, err := s.readMetaDisk(e.Name()); err == nil {
			s.metas[src.ID] = src
		}
	}
	return s, nil
}

func cloneSource(src Source) Source {
	if src.UsedIn == nil {
		src.UsedIn = []Use{}
	} else {
		src.UsedIn = append([]Use(nil), src.UsedIn...)
	}
	return src
}

func newID() (string, error) {
	var b [16]byte
	if _, err := rand.Read(b[:]); err != nil {
		return "", err
	}
	return hex.EncodeToString(b[:]), nil
}

// path of a file of a source. The id has the form of newID or nothing is returned: no other text becomes a path.
func (s *Store) path(id string, file string) (string, error) {
	if !idPattern.MatchString(id) {
		return "", ErrNotFound
	}
	return filepath.Join(s.dir, id, file), nil
}

// CleanName makes a display name from what the browser sent: the last path part, no control characters, at most 200
// characters. The name is never used as a path.
func CleanName(name string) (string, error) {
	name = strings.ReplaceAll(name, "\\", "/")
	if i := strings.LastIndex(name, "/"); i >= 0 {
		name = name[i+1:]
	}
	var b strings.Builder
	for _, r := range name {
		if r >= ' ' && r != 0x7f && r != utf8.RuneError && !(r >= 0x80 && r < 0xa0) {
			b.WriteRune(r)
		}
	}
	out := strings.TrimSpace(b.String())
	if r := []rune(out); len(r) > maxName {
		out = string(r[:maxName])
	}
	if out == "" || out == "." || out == ".." {
		return "", ErrInvalid
	}
	return out, nil
}

// Add stores an upload read from r (at most MaxFileBytes) and returns its metadata. origin is shown in the detail
// view: "Uploaded from this PC" or the address a fetch came from.
func (s *Store) Add(name, kind, origin string, r io.Reader) (Source, error) {
	return s.AddContext(context.Background(), name, kind, origin, r)
}

// AddContext stores an upload with request context for optional audio transcription and returns its metadata.
func (s *Store) AddContext(ctx context.Context, name, kind, origin string, r io.Reader) (Source, error) {
	name, err := CleanName(name)
	if err != nil {
		return Source{}, err
	}
	s.mu.Lock()
	full := len(s.metas) >= s.max
	transcriber := s.Transcriber
	s.mu.Unlock()
	if full {
		return Source{}, ErrFull
	}
	data, err := io.ReadAll(io.LimitReader(r, MaxFileBytes+1))
	if err != nil {
		return Source{}, err
	}
	if len(data) > MaxFileBytes {
		return Source{}, ErrTooLarge
	}
	id, err := newID()
	if err != nil {
		return Source{}, err
	}
	text, hasText, err := extractSourceText(ctx, name, data, transcriber)
	if err != nil {
		return Source{}, err
	}
	if err := s.writeFiles(id, data, text, hasText); err != nil {
		_ = os.RemoveAll(filepath.Join(s.dir, id))
		return Source{}, err
	}
	src, idx, err := s.commitAdded(id, name, kind, origin, int64(len(data)), hasText)
	if err != nil {
		_ = os.RemoveAll(filepath.Join(s.dir, id))
		return Source{}, err
	}
	if hasText && idx != nil {
		_ = idx.Put(id, name, text) // the index catches up later (#48); a failure does not lose the source
	}
	return src, nil
}

func (s *Store) commitAdded(id, name, kind, origin string, size int64, hasText bool) (Source, Index, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.metas) >= s.max {
		return Source{}, nil, ErrFull
	}
	now := s.now().UTC()
	src := Source{
		ID: id, Name: name, Kind: kind, Origin: origin, Size: size,
		Added: now, LastUsed: now, HasText: hasText, UsedIn: []Use{},
	}
	if err := s.saveMeta(src); err != nil {
		return Source{}, nil, err
	}
	return cloneSource(src), s.Index, nil
}

func (s *Store) writeFiles(id string, original []byte, text string, hasText bool) error {
	if err := os.Mkdir(filepath.Join(s.dir, id), 0o700); err != nil {
		return err
	}
	files := map[string][]byte{"original": original}
	if hasText {
		files["text.md"] = []byte(text)
	}
	for name, data := range files {
		p, _ := s.path(id, name)
		if err := os.WriteFile(p, data, 0o600); err != nil {
			return err
		}
	}
	return nil
}

func (s *Store) saveMeta(src Source) error {
	p, err := s.path(src.ID, "meta.json")
	if err != nil {
		return err
	}
	data, err := json.Marshal(src)
	if err != nil {
		return err
	}
	tmp, err := os.CreateTemp(filepath.Dir(p), ".meta-*") // mode 0600
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	_, werr := tmp.Write(data)
	if cerr := tmp.Close(); werr == nil {
		werr = cerr
	}
	if werr != nil {
		return werr
	}
	if err := os.Rename(tmp.Name(), p); err != nil {
		return err
	}
	s.metas[src.ID] = cloneSource(src)
	return nil
}

func (s *Store) all() ([]Source, error) {
	out := make([]Source, 0, len(s.metas))
	for _, src := range s.metas {
		out = append(out, cloneSource(src))
	}
	return out, nil
}

func (s *Store) meta(id string) (Source, error) {
	if !idPattern.MatchString(id) {
		return Source{}, ErrNotFound
	}
	src, ok := s.metas[id]
	if !ok {
		return Source{}, ErrNotFound
	}
	return cloneSource(src), nil
}

func (s *Store) readMetaDisk(id string) (Source, error) {
	p, err := s.path(id, "meta.json")
	if err != nil {
		return Source{}, err
	}
	data, err := os.ReadFile(p)
	if errors.Is(err, fs.ErrNotExist) {
		return Source{}, ErrNotFound
	}
	if err != nil {
		return Source{}, err
	}
	var src Source
	if json.Unmarshal(data, &src) != nil || src.ID != id {
		return Source{}, fmt.Errorf("sources: damaged meta.json of %s", id)
	}
	return cloneSource(src), nil
}

// Get returns one source.
func (s *Store) Get(id string) (Source, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.meta(id)
}

// Filter of List: query, kind ("" for all), and optional scope isolation (VisibleTo or SharedOnly).
type Filter struct {
	Query, Kind, VisibleTo string
	SharedOnly             bool
}

// List returns the sources that match, newest first.
func (s *Store) List(f Filter) ([]Source, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	all, err := s.all()
	if err != nil {
		return nil, err
	}
	q := strings.ToLower(strings.TrimSpace(f.Query))
	out := []Source{}
	for _, src := range all {
		if !matchesScopeFilter(src, f) || (f.Kind != "" && src.Kind != f.Kind) || (q != "" && !s.matches(src, q)) {
			continue
		}
		out = append(out, src)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Added.After(out[j].Added) })
	return out, nil
}

func (s *Store) matches(src Source, q string) bool {
	if strings.Contains(strings.ToLower(src.Name), q) || strings.Contains(strings.ToLower(src.Origin), q) {
		return true
	}
	if !src.HasText {
		return false
	}
	text, err := s.readText(src.ID)
	return err == nil && strings.Contains(strings.ToLower(text), q)
}

func (s *Store) readText(id string) (string, error) {
	p, err := s.path(id, "text.md")
	if err != nil {
		return "", err
	}
	data, err := os.ReadFile(p)
	return string(data), err
}

// Text returns the text version (Markdown) and counts as a use.
func (s *Store) Text(id string) (string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	src, err := s.meta(id)
	if err != nil {
		return "", err
	}
	if !src.HasText {
		return "", ErrNotFound
	}
	s.touch(src)
	return s.readText(id)
}

// Original opens the stored file; the caller closes it. Opening it counts as a use.
func (s *Store) Original(id string) (*os.File, Source, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	src, err := s.meta(id)
	if err != nil {
		return nil, Source{}, err
	}
	p, _ := s.path(id, "original")
	f, err := os.Open(p)
	if err != nil {
		return nil, Source{}, err
	}
	s.touch(src)
	return f, src, nil
}

func (s *Store) touch(src Source) {
	src.LastUsed = s.now().UTC()
	_ = s.saveMeta(src)
}

// RecordUse notes that a chat or a note used a source: it shows under "Used in" and restarts the forgetting clock.
// The chat and the notes call it when they cite a source.
func (s *Store) RecordUse(id string, u Use) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	src, err := s.meta(id)
	if err != nil {
		return err
	}
	if len(u.Title) > maxName {
		u.Title = string([]rune(u.Title)[:maxName])
	}
	found := false
	for _, have := range src.UsedIn {
		found = found || (have.Kind == u.Kind && have.Ref == u.Ref)
	}
	if !found && len(src.UsedIn) < 50 {
		src.UsedIn = append(src.UsedIn, u)
	}
	src.LastUsed = s.now().UTC()
	return s.saveMeta(src)
}

// SetKeep marks a source as exempt from the forgetting.
func (s *Store) SetKeep(id string, keep bool) (Source, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	src, err := s.meta(id)
	if err != nil {
		return Source{}, err
	}
	src.Keep = keep
	return src, s.saveMeta(src)
}

// Delete purges a source: original, text version and metadata go, and the index forgets it. The files are removed
// first; an index that fails to forget is reported after, so the user is told, but the source is gone.
func (s *Store) Delete(id string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.purge(id)
}

func (s *Store) purge(id string) error {
	p, err := s.path(id, "")
	if err != nil {
		return err
	}
	info, err := os.Lstat(p)
	if errors.Is(err, fs.ErrNotExist) {
		return ErrNotFound
	}
	if err != nil {
		return err
	}
	if !info.IsDir() {
		return ErrNotFound // a link or a file under an id's name is not a source and is not followed
	}
	if err := os.RemoveAll(p); err != nil {
		return err
	}
	delete(s.metas, id)
	if s.Index != nil {
		return s.Index.Purge(id)
	}
	return nil
}

// Media opens the stored file to play or show it, without counting a use: a player asks for the same file in many
// ranges.
func (s *Store) Media(id string) (*os.File, Source, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	src, err := s.meta(id)
	if err != nil {
		return nil, Source{}, err
	}
	p, _ := s.path(id, "original")
	f, err := os.Open(p)
	return f, src, err
}
