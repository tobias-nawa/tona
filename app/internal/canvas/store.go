// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package canvas

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"sync"
	"time"
)

var (
	chatID  = regexp.MustCompile(`^[0-9a-f]{32}$`) // chat ids are made by the app: only this form becomes a path
	blockID = regexp.MustCompile(`^[0-9a-f]{16}$`)
)

// Version is one state of a block; every change adds one.
type Version struct {
	ID      string    `json:"id"`
	Time    time.Time `json:"time"`
	By      string    `json:"by"`
	Title   string    `json:"title"`
	Content Content   `json:"content"`
	Note    string    `json:"note"` // "created", "edited", "restored", "deleted", "brought back"
}

// Block is one block of a canvas. Versions are kept in the file and left out of what the page gets.
type Block struct {
	ID       string    `json:"id"`
	Type     string    `json:"type"`
	Title    string    `json:"title"`
	By       string    `json:"by"` // who made the block
	Content  Content   `json:"content"`
	Rev      int       `json:"rev"`
	Created  time.Time `json:"created"`
	Updated  time.Time `json:"updated"`
	Deleted  bool      `json:"deleted,omitempty"`
	Versions []Version `json:"versions,omitempty"`
}

// View is a block as the page gets it.
func (b Block) View() Block {
	b.Versions = nil
	return b
}

type file struct {
	Blocks []Block `json:"blocks"`
}

// SourceCheck says whether a source id names a source of the kind ("image" or "audio").
type SourceCheck func(id, kind string) bool

// Store is the folder of all canvases, one file per chat.
type Store struct {
	mu    sync.Mutex
	dir   string
	check SourceCheck
	// Used, when set, is told about every image or audio source a block names, so Sources can show where it is used.
	Used func(chat, source string)
	now  func() time.Time
}

// Open creates the folder (mode 0700).
func Open(dir string, check SourceCheck) (*Store, error) {
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, err
	}
	return &Store{dir: dir, check: check, now: func() time.Time { return time.Now().UTC() }}, nil
}

func (s *Store) path(chat string) (string, error) {
	if !chatID.MatchString(chat) {
		return "", ErrNotFound
	}
	return filepath.Join(s.dir, chat+".json"), nil
}

func (s *Store) load(chat string) (file, error) {
	p, err := s.path(chat)
	if err != nil {
		return file{}, err
	}
	data, err := os.ReadFile(p)
	if errors.Is(err, fs.ErrNotExist) {
		return file{}, nil
	}
	if err != nil {
		return file{}, err
	}
	var f file
	if len(data) > MaxFileBytes || json.Unmarshal(data, &f) != nil {
		return file{}, errors.New("canvas: damaged file") // not guessed at: the user's blocks are not replaced
	}
	return f, nil
}

func (s *Store) save(chat string, f file) error {
	p, err := s.path(chat)
	if err != nil {
		return err
	}
	data, err := json.Marshal(f)
	if err != nil {
		return err
	}
	if len(data) > MaxFileBytes {
		return ErrFull
	}
	tmp, err := os.CreateTemp(s.dir, ".canvas-*") // mode 0600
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
	return os.Rename(tmp.Name(), p)
}

func newID() string {
	var b [8]byte
	_, _ = rand.Read(b[:])
	return hex.EncodeToString(b[:])
}

func (s *Store) index(f file, id string) (int, error) {
	if !blockID.MatchString(id) {
		return 0, ErrNotFound
	}
	i := slices.IndexFunc(f.Blocks, func(b Block) bool { return b.ID == id })
	if i < 0 {
		return 0, ErrNotFound
	}
	return i, nil
}

func live(f file) int {
	n := 0
	for _, b := range f.Blocks {
		if !b.Deleted {
			n++
		}
	}
	return n
}

// List returns the blocks in order, without deleted ones and without versions.
func (s *Store) List(chat string) ([]Block, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	f, err := s.load(chat)
	if err != nil {
		return nil, err
	}
	out := []Block{}
	for _, b := range f.Blocks {
		if !b.Deleted {
			out = append(out, b.View())
		}
	}
	return out, nil
}

// Get returns a single live block by id, without its version history.
func (s *Store) Get(chat, id string) (Block, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	f, err := s.load(chat)
	if err != nil {
		return Block{}, err
	}
	i, err := s.index(f, id)
	if err != nil || f.Blocks[i].Deleted {
		return Block{}, ErrNotFound
	}
	return f.Blocks[i].View(), nil
}

// Deleted returns the deleted blocks, which can be brought back.
func (s *Store) Deleted(chat string) ([]Block, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	f, err := s.load(chat)
	if err != nil {
		return nil, err
	}
	out := []Block{}
	for _, b := range f.Blocks {
		if b.Deleted {
			out = append(out, b.View())
		}
	}
	return out, nil
}

func addVersion(b *Block, by, note string, at time.Time) {
	b.Versions = append(b.Versions, Version{ID: newID(), Time: at, By: by, Title: b.Title, Content: b.Content, Note: note})
	if len(b.Versions) > MaxVersions {
		b.Versions = b.Versions[len(b.Versions)-MaxVersions:]
	}
	b.Rev++
	b.Updated = at
}

func checkBy(by string) bool { return by == You || by == Model }

// Add appends a block after the block with id after ("" for the end) and returns it.
func (s *Store) Add(chat, by, typ, title string, c Content, after string) (Block, error) {
	title = cleanLine(title, MaxTitle)
	if !checkBy(by) || title == "" {
		return Block{}, ErrInvalid
	}
	c, err := clean(typ, c, s.check)
	if err != nil {
		return Block{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	f, err := s.load(chat)
	if err != nil {
		return Block{}, err
	}
	if live(f) >= MaxBlocks {
		return Block{}, ErrFull
	}
	at := s.now()
	b := Block{ID: newID(), Type: typ, Title: title, By: by, Content: c, Created: at}
	addVersion(&b, by, "created", at)
	pos := len(f.Blocks)
	if after != "" {
		i, err := s.index(f, after)
		if err != nil {
			return Block{}, err
		}
		pos = i + 1
	}
	f.Blocks = slices.Insert(f.Blocks, pos, b)
	s.used(chat, c)
	return b.View(), s.save(chat, f)
}

func (s *Store) used(chat string, c Content) {
	if s.Used != nil && c.Source != "" {
		s.Used(chat, c.Source)
	}
}

// Edit changes the title and/or the content of a block. rev is the revision the editor started from; a block that
// changed since is a conflict (0 skips the check, for the model, which reads the block just before).
func (s *Store) Edit(chat, id, by string, title *string, c *Content, rev int) (Block, error) {
	return s.change(chat, id, by, "edited", rev, func(b *Block) error {
		if title != nil {
			t := cleanLine(*title, MaxTitle)
			if t == "" {
				return ErrInvalid
			}
			b.Title = t
		}
		if c != nil {
			nc, err := clean(b.Type, *c, s.check)
			if err != nil {
				return err
			}
			b.Content = nc
			s.used(chat, nc)
		}
		return nil
	})
}

func (s *Store) change(chat, id, by, note string, rev int, apply func(*Block) error) (Block, error) {
	if !checkBy(by) {
		return Block{}, ErrInvalid
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	f, err := s.load(chat)
	if err != nil {
		return Block{}, err
	}
	i, err := s.index(f, id)
	if err != nil {
		return Block{}, err
	}
	b := &f.Blocks[i]
	if b.Deleted && note != "brought back" {
		return Block{}, ErrNotFound
	}
	if rev != 0 && rev != b.Rev {
		return Block{}, ErrConflict
	}
	if err := apply(b); err != nil {
		return Block{}, err
	}
	addVersion(b, by, note, s.now())
	return b.View(), s.save(chat, f)
}

// Move puts a block at position to among the live blocks (0 is the top).
func (s *Store) Move(chat, id string, to int) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	f, err := s.load(chat)
	if err != nil {
		return err
	}
	i, err := s.index(f, id)
	if err != nil || f.Blocks[i].Deleted {
		return ErrNotFound
	}
	b := f.Blocks[i]
	f.Blocks = slices.Delete(f.Blocks, i, i+1)
	var liveAt []int // positions of live blocks in the file
	for j, o := range f.Blocks {
		if !o.Deleted {
			liveAt = append(liveAt, j)
		}
	}
	to = min(max(to, 0), len(liveAt))
	pos := len(f.Blocks)
	if to < len(liveAt) {
		pos = liveAt[to]
	}
	f.Blocks = slices.Insert(f.Blocks, pos, b)
	return s.save(chat, f)
}

// Delete hides a block; its versions stay, and Undelete brings it back.
func (s *Store) Delete(chat, id, by string) error {
	_, err := s.change(chat, id, by, "deleted", 0, func(b *Block) error { b.Deleted = true; return nil })
	return err
}

// Undelete brings a deleted block back where it was.
func (s *Store) Undelete(chat, id, by string) (Block, error) {
	return s.change(chat, id, by, "brought back", 0, func(b *Block) error { b.Deleted = false; return nil })
}

// Versions returns the versions of a block, newest first.
func (s *Store) Versions(chat, id string) ([]Version, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	f, err := s.load(chat)
	if err != nil {
		return nil, err
	}
	i, err := s.index(f, id)
	if err != nil {
		return nil, err
	}
	out := slices.Clone(f.Blocks[i].Versions)
	slices.Reverse(out)
	return out, nil
}

// Restore makes an earlier version the current state; that is a new version, so nothing is lost.
func (s *Store) Restore(chat, id, by, version string) (Block, error) {
	return s.change(chat, id, by, "restored", 0, func(b *Block) error {
		i := slices.IndexFunc(b.Versions, func(v Version) bool { return v.ID == version })
		if i < 0 {
			return ErrNotFound
		}
		b.Title, b.Content = b.Versions[i].Title, b.Versions[i].Content
		return nil
	})
}

// DeleteChat removes the canvas of a deleted chat from the disk.
func (s *Store) DeleteChat(chat string) error {
	p, err := s.path(chat)
	if err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := os.Remove(p); err != nil && !errors.Is(err, fs.ErrNotExist) {
		return err
	}
	return nil
}
