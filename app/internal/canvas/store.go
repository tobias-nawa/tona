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
	chatID   = regexp.MustCompile(`^[0-9a-f]{32}$`) // chat ids are made by the app: only this form becomes a path
	widgetID = regexp.MustCompile(`^[0-9a-f]{16}$`)
)

// Version is one state of a widget; every change adds one.
type Version struct {
	ID      string    `json:"id"`
	Time    time.Time `json:"time"`
	By      string    `json:"by"`
	Title   string    `json:"title"`
	Content Content   `json:"content"`
	Note    string    `json:"note"` // "created", "edited", "restored", "deleted", "brought back"
}

// Widget is one widget of a canvas. Versions are kept in the file and left out of what the page gets.
type Widget struct {
	ID       string    `json:"id"`
	Type     string    `json:"type"`
	Title    string    `json:"title"`
	By       string    `json:"by"` // who made the widget
	Content  Content   `json:"content"`
	Rev      int       `json:"rev"`
	Created  time.Time `json:"created"`
	Updated  time.Time `json:"updated"`
	Deleted  bool      `json:"deleted,omitempty"`
	Versions []Version `json:"versions,omitempty"`
}

// View is a widget as the page gets it.
func (w Widget) View() Widget {
	w.Versions = nil
	return w
}

type file struct {
	Widgets []Widget `json:"widgets"`
}

// SourceCheck says whether a source id names a source of the kind ("image" or "audio").
type SourceCheck func(id, kind string) bool

type clockKey struct {
	chat   string
	widget string
}

// Store is the folder of all canvases, one file per chat.
type Store struct {
	mu    sync.Mutex
	dir   string
	check SourceCheck
	// Used, when set, is told about every image or audio source a widget names, so Sources can show where it is used.
	Used        func(chat, source string)
	now         func() time.Time
	armedClocks map[clockKey]int64 // running, non-fired clock widgets mapped to target_at ms
}

// Open creates the folder (mode 0700) and indexes any currently armed canvas clocks in memory.
func Open(dir string, check SourceCheck) (*Store, error) {
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, err
	}
	s := &Store{
		dir:         dir,
		check:       check,
		now:         func() time.Time { return time.Now().UTC() },
		armedClocks: map[clockKey]int64{},
	}
	s.indexArmedClocksLocked()
	return s, nil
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
	var raw struct {
		Widgets []Widget `json:"widgets"`
		Blocks  []Widget `json:"blocks"`
	}
	if len(data) > MaxFileBytes || json.Unmarshal(data, &raw) != nil {
		return file{}, errors.New("canvas: damaged file") // not guessed at: the user's widgets are not replaced
	}
	if len(raw.Widgets) == 0 && len(raw.Blocks) > 0 {
		return file{Widgets: raw.Blocks}, nil
	}
	return file{Widgets: raw.Widgets}, nil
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
	if werr == nil {
		werr = tmp.Sync()
	}
	if cerr := tmp.Close(); werr == nil {
		werr = cerr
	}
	if werr != nil {
		return werr
	}
	if err := os.Rename(tmp.Name(), p); err != nil {
		return err
	}
	s.syncArmedClocksLocked(chat, f)
	return nil
}

func newID() string {
	var b [8]byte
	_, _ = rand.Read(b[:])
	return hex.EncodeToString(b[:])
}

func (s *Store) index(f file, id string) (int, error) {
	if !widgetID.MatchString(id) {
		return 0, ErrNotFound
	}
	i := slices.IndexFunc(f.Widgets, func(w Widget) bool { return w.ID == id })
	if i < 0 {
		return 0, ErrNotFound
	}
	return i, nil
}

func live(f file) int {
	n := 0
	for _, w := range f.Widgets {
		if !w.Deleted {
			n++
		}
	}
	return n
}

// List returns the widgets in order, without deleted ones and without versions.
func (s *Store) List(chat string) ([]Widget, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	f, err := s.load(chat)
	if err != nil {
		return nil, err
	}
	out := []Widget{}
	for _, w := range f.Widgets {
		if !w.Deleted {
			out = append(out, w.View())
		}
	}
	return out, nil
}

// Get returns a single live widget by id, without its version history.
func (s *Store) Get(chat, id string) (Widget, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	f, err := s.load(chat)
	if err != nil {
		return Widget{}, err
	}
	i, err := s.index(f, id)
	if err != nil || f.Widgets[i].Deleted {
		return Widget{}, ErrNotFound
	}
	return f.Widgets[i].View(), nil
}

// GetAny returns a single widget by id whether live or deleted, without its version history.
func (s *Store) GetAny(chat, id string) (Widget, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	f, err := s.load(chat)
	if err != nil {
		return Widget{}, err
	}
	i, err := s.index(f, id)
	if err != nil {
		return Widget{}, err
	}
	return f.Widgets[i].View(), nil
}

// GetVersion returns one historical version of a live widget by version id.
func (s *Store) GetVersion(chat, id, version string) (Version, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	f, err := s.load(chat)
	if err != nil {
		return Version{}, err
	}
	i, err := s.index(f, id)
	if err != nil || f.Widgets[i].Deleted {
		return Version{}, ErrNotFound
	}
	vi := slices.IndexFunc(f.Widgets[i].Versions, func(v Version) bool { return v.ID == version })
	if vi < 0 {
		return Version{}, ErrNotFound
	}
	return f.Widgets[i].Versions[vi], nil
}

// Deleted returns the deleted widgets, which can be brought back.
func (s *Store) Deleted(chat string) ([]Widget, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	f, err := s.load(chat)
	if err != nil {
		return nil, err
	}
	out := []Widget{}
	for _, w := range f.Widgets {
		if w.Deleted {
			out = append(out, w.View())
		}
	}
	return out, nil
}

func addVersion(w *Widget, by, note string, at time.Time) {
	w.Versions = append(w.Versions, Version{ID: newID(), Time: at, By: by, Title: w.Title, Content: w.Content, Note: note})
	if len(w.Versions) > MaxVersions {
		w.Versions = w.Versions[len(w.Versions)-MaxVersions:]
	}
	w.Rev++
	w.Updated = at
}

func checkBy(by string) bool { return by == You || by == Model }

// Add appends a widget after the widget with id after ("" for the end) and returns it.
func (s *Store) Add(chat, by, typ, title string, c Content, after string) (Widget, error) {
	title = cleanLine(title, MaxTitle)
	if !checkBy(by) || title == "" {
		return Widget{}, ErrInvalid
	}
	c, err := clean(typ, c, s.check)
	if err != nil {
		return Widget{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	f, err := s.load(chat)
	if err != nil {
		return Widget{}, err
	}
	if live(f) >= MaxWidgets {
		return Widget{}, ErrFull
	}
	at := s.now()
	w := Widget{ID: newID(), Type: typ, Title: title, By: by, Content: c, Created: at}
	addVersion(&w, by, "created", at)
	pos := len(f.Widgets)
	if after != "" {
		i, err := s.index(f, after)
		if err != nil {
			return Widget{}, err
		}
		pos = i + 1
	}
	f.Widgets = slices.Insert(f.Widgets, pos, w)
	s.used(chat, c)
	return w.View(), s.save(chat, f)
}

func (s *Store) used(chat string, c Content) {
	if s.Used != nil && c.Source != "" {
		s.Used(chat, c.Source)
	}
}

// Edit changes the title and/or the content of a widget. rev is the revision the editor started from; a widget that
// changed since is a conflict (0 skips the check, for the model, which reads the widget just before).
func (s *Store) Edit(chat, id, by string, title *string, c *Content, rev int) (Widget, error) {
	return s.edit(chat, id, by, title, c, changeOpts{rev: rev})
}

func (s *Store) edit(chat, id, by string, title *string, c *Content, opts changeOpts) (Widget, error) {
	return s.changeGuarded(chat, id, by, "edited", opts, func(w *Widget) error {
		if title != nil {
			t := cleanLine(*title, MaxTitle)
			if t == "" {
				return ErrInvalid
			}
			w.Title = t
		}
		if c != nil {
			if opts.allow != nil && !opts.allow(*c) {
				return ErrRestricted
			}
			nc, err := clean(w.Type, *c, s.check)
			if err != nil {
				return err
			}
			w.Content = nc
			s.used(chat, nc)
		}
		return nil
	})
}

func (s *Store) change(chat, id, by, note string, rev int, apply func(*Widget) error) (Widget, error) {
	return s.changeGuarded(chat, id, by, note, changeOpts{rev: rev}, apply)
}

// changeOpts carries the optional checks of a change: the expected revision and whether local widgets are hidden.
type changeOpts struct {
	rev       int
	denyLocal bool
	allow     func(Content) bool // extra rule checked under the lock on the stored content; nil allows all
}

// changeGuarded is change with an optional check, made under the same lock, that hides local-scope widgets.
func (s *Store) changeGuarded(chat, id, by, note string, opts changeOpts, apply func(*Widget) error) (Widget, error) {
	if !checkBy(by) {
		return Widget{}, ErrInvalid
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	f, err := s.load(chat)
	if err != nil {
		return Widget{}, err
	}
	i, err := s.index(f, id)
	if err != nil {
		return Widget{}, err
	}
	w := &f.Widgets[i]
	if w.Deleted && note != "brought back" {
		return Widget{}, ErrNotFound
	}
	if (opts.denyLocal && w.Content.Local) || (opts.allow != nil && !opts.allow(w.Content)) {
		return Widget{}, ErrNotFound
	}
	if opts.rev != 0 && opts.rev != w.Rev {
		return Widget{}, ErrConflict
	}
	if err := apply(w); err != nil {
		return Widget{}, err
	}
	addVersion(w, by, note, s.now())
	return w.View(), s.save(chat, f)
}

// Move puts a widget at position to among the live widgets (0 is the top).
func (s *Store) Move(chat, id string, to int) error {
	return s.MoveAmong(chat, id, to, nil)
}

// MoveAmong is Move where to counts only the live widgets for which visible returns true (nil means all). A paired
// device sees a filtered list, so its index must not be applied to the full file.
func (s *Store) MoveAmong(chat, id string, to int, visible func(Widget) bool) error {
	return s.moveAmong(chat, id, to, visible, nil)
}

// moveAmong is MoveAmong plus hide, evaluated under the lock on the moved widget; true answers ErrNotFound.
func (s *Store) moveAmong(chat, id string, to int, visible, hide func(Widget) bool) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	f, err := s.load(chat)
	if err != nil {
		return err
	}
	i, err := s.index(f, id)
	if err != nil || f.Widgets[i].Deleted || (hide != nil && hide(f.Widgets[i].View())) {
		return ErrNotFound
	}
	w := f.Widgets[i]
	f.Widgets = slices.Delete(f.Widgets, i, i+1)
	var liveAt []int // positions of counted widgets in the file
	for j, o := range f.Widgets {
		if !o.Deleted && (visible == nil || visible(o.View())) {
			liveAt = append(liveAt, j)
		}
	}
	to = min(max(to, 0), len(liveAt))
	pos := len(f.Widgets)
	if to < len(liveAt) {
		pos = liveAt[to]
	}
	f.Widgets = slices.Insert(f.Widgets, pos, w)
	return s.save(chat, f)
}

// Delete hides a widget; its versions stay, and Undelete brings it back.
func (s *Store) Delete(chat, id, by string) error {
	_, err := s.change(chat, id, by, "deleted", 0, func(w *Widget) error { w.Deleted = true; return nil })
	return err
}

// Undelete brings a deleted widget back where it was.
func (s *Store) Undelete(chat, id, by string) (Widget, error) {
	return s.change(chat, id, by, "brought back", 0, func(w *Widget) error { w.Deleted = false; return nil })
}

// Versions returns the versions of a widget, newest first.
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
	out := slices.Clone(f.Widgets[i].Versions)
	slices.Reverse(out)
	return out, nil
}

// Restore makes an earlier version the current state; that is a new version, so nothing is lost.
func (s *Store) Restore(chat, id, by, version string) (Widget, error) {
	return s.change(chat, id, by, "restored", 0, func(w *Widget) error { return restoreVersion(w, version, nil) })
}

// restoreVersion copies a version into the widget; allow, when set, may refuse that version's content.
func restoreVersion(w *Widget, version string, allow func(Content) bool) error {
	i := slices.IndexFunc(w.Versions, func(v Version) bool { return v.ID == version })
	if i < 0 {
		return ErrNotFound
	}
	if allow != nil && !allow(w.Versions[i].Content) {
		return ErrRestricted
	}
	w.Title, w.Content = w.Versions[i].Title, w.Versions[i].Content
	return nil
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
	s.clearArmedClocksForChatLocked(chat)
	return nil
}
