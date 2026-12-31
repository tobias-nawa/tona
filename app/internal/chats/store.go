// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Package chats keeps the conversations on this PC: one JSON file per chat in the data directory.
package chats

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode"
	"unicode/utf8"
)

// Limits that keep one chat file readable in one go and stop a runaway request from filling the disk.
const (
	MaxTitle     = 120       // runes
	MaxContent   = 256 << 10 // bytes per message
	MaxChatBytes = 32 << 20  // bytes per chat file
	DefaultTitle = "New chat"
)

var (
	// ErrNotFound is returned for an unknown or malformed chat id.
	ErrNotFound = errors.New("chat not found")
	// ErrTooLarge is returned when a message or the whole chat exceeds its limit.
	ErrTooLarge = errors.New("chat or message too large")
	// ErrInvalid is returned for an empty or malformed title or message.
	ErrInvalid = errors.New("invalid title or message")

	// ids are made here and never come from a user: 128 random bits, hex. Only names of this form become paths.
	idPattern = regexp.MustCompile(`^[0-9a-f]{32}$`)
)

// Attachment stores lightweight metadata of a file or image attached to a user turn.
type Attachment struct {
	Name     string `json:"name"`
	Kind     string `json:"kind"` // "image", "text", "spreadsheet", or "document"
	Mime     string `json:"mime"`
	Size     int    `json:"size,omitempty"`
	SourceID string `json:"source_id,omitempty"`
	Scope    string `json:"scope,omitempty"` // "shared" (default) or "local"
}

// Message is one turn or a persisted compaction boundary (Role == "compact").
type Message struct {
	Role           string       `json:"role"`
	Content        string       `json:"content"`
	Reasoning      string       `json:"reasoning,omitempty"`
	Attachments    []Attachment `json:"attachments,omitempty"`
	Ran            []Ran        `json:"ran,omitempty"`       // what the chat did on the canvas or web for this answer
	Sources        []WebSource  `json:"sources,omitempty"`   // citable web sources fetched for this answer (#106)
	Citations      []Citation   `json:"citations,omitempty"` // local documents and notes cited by this answer (#639)
	CompactedCount int          `json:"compacted_count,omitempty"`
	Scope          string       `json:"scope,omitempty"` // "shared" (default) or "local"
	Time           time.Time    `json:"time"`
	Stopped        bool         `json:"stopped,omitempty"`
	Ended          string       `json:"ended,omitempty"` // "length" or "loop": the engine cut the answer off (not the user)
	Usage          *Usage       `json:"usage,omitempty"` // context use and speed of the last engine step of this answer
}

// Usage is shown under an answer: Prompt+Completion tokens of Ctx (the window of the model at that time, 0 unknown),
// and the decode speed in tokens per second (0 unknown).
type Usage struct {
	Prompt     int     `json:"prompt"`
	Completion int     `json:"completion"`
	Ctx        int     `json:"ctx,omitempty"`
	PerSecond  float64 `json:"per_second,omitempty"`
}

// Citation records a local document page or note referenced by an assistant turn (#639).
type Citation struct {
	Kind  string `json:"kind"` // "document" or "note"
	ID    string `json:"id"`   // document id or note path
	Title string `json:"title"`
	Page  int    `json:"page,omitempty"`
}

// WebSource records a web page or fetched file stored in Sources and cited by an assistant turn.
type WebSource struct {
	ID    string `json:"id,omitempty"`
	Title string `json:"title"`
	URL   string `json:"url"`
	Host  string `json:"host"`
	Kind  string `json:"kind"`
}

// Ran is one line of what the model did while it answered, such as "Added Key points to the canvas".
type Ran struct {
	Text         string `json:"text"`
	Failed       bool   `json:"failed,omitempty"`
	AutoApproved bool   `json:"auto_approved,omitempty"`
}

// Meta is what the chat list shows.
type Meta struct {
	ID      string    `json:"id"`
	Title   string    `json:"title"`
	Created time.Time `json:"created"`
	Updated time.Time `json:"updated"`
}

// Chat is a whole conversation.
type Chat struct {
	Meta
	Messages []Message `json:"messages"`
}

// Store is safe for concurrent use by one process.
type Store struct {
	dir       string
	mu        sync.Mutex
	metas     map[string]Meta
	metaCache map[string]cachedChatMeta
	now       func() time.Time
	gen       atomic.Uint64 // counts the writes and deletes, for the search index
	// Skipped names the chat files Open could not read.
	Skipped []string
}

// Open creates the directory (mode 0700) if needed and reads the list of chats,
// reusing cached metadata from metas.json for unchanged files.
func Open(dir string) (*Store, error) {
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, fmt.Errorf("chat directory: %w", err)
	}
	s := &Store{
		dir:       dir,
		metas:     map[string]Meta{},
		metaCache: map[string]cachedChatMeta{},
		now:       func() time.Time { return time.Now().UTC() },
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, fmt.Errorf("chat directory: %w", err)
	}
	cached := s.loadMetaIndex()
	dirty := cached == nil
	for _, e := range entries {
		if s.loadChatEntry(e, cached) {
			dirty = true
		}
	}
	if dirty || len(cached) != len(s.metaCache) {
		s.saveMetaIndexLocked()
	}
	return s, nil
}

func (s *Store) loadChatEntry(e os.DirEntry, cached map[string]cachedChatMeta) bool {
	id, ok := strings.CutSuffix(e.Name(), ".json")
	if !ok || !idPattern.MatchString(id) || !e.Type().IsRegular() {
		return false
	}
	info, infoErr := e.Info()
	if infoErr == nil {
		if hit, ok := cached[id]; ok && hit.Meta.ID == id && hit.Size == info.Size() && hit.ModNano == info.ModTime().UnixNano() {
			s.metas[id] = hit.Meta
			s.metaCache[id] = hit
			return false
		}
	}
	c, err := s.read(id)
	if err != nil {
		// A damaged file stays on disk for the user to inspect; the other chats still open
		s.Skipped = append(s.Skipped, err.Error())
		return true
	}
	s.metas[id] = c.Meta
	if infoErr == nil {
		s.metaCache[id] = cachedChatMeta{Meta: c.Meta, Size: info.Size(), ModNano: info.ModTime().UnixNano()}
	}
	return true
}

// List returns every chat, the most recently updated first.
func (s *Store) List() []Meta {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]Meta, 0, len(s.metas))
	for _, m := range s.metas {
		out = append(out, m)
	}
	slices.SortFunc(out, func(a, b Meta) int {
		if c := b.Updated.Compare(a.Updated); c != 0 {
			return c
		}
		return strings.Compare(a.ID, b.ID)
	})
	return out
}

// Create starts an empty chat.
func (s *Store) Create(title string) (Chat, error) {
	if title == "" {
		title = DefaultTitle
	}
	title, err := CleanTitle(title)
	if err != nil {
		return Chat{}, err
	}
	id, err := newID()
	if err != nil {
		return Chat{}, err
	}
	now := s.now()
	c := Chat{Meta: Meta{ID: id, Title: title, Created: now, Updated: now}, Messages: []Message{}}
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.write(c); err != nil {
		return Chat{}, err
	}
	s.metas[id] = c.Meta
	s.recordMetaCacheLocked(c.Meta)
	return c, nil
}

// Get reads one chat.
func (s *Store) Get(id string) (Chat, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.metas[id]; !ok {
		return Chat{}, ErrNotFound
	}
	return s.read(id)
}

// Has reports whether a chat with this id exists.
func (s *Store) Has(id string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	_, ok := s.metas[id]
	return ok
}

// Rename sets a new title.
func (s *Store) Rename(id, title string) (Meta, error) {
	title, err := CleanTitle(title)
	if err != nil {
		return Meta{}, err
	}
	c, err := s.update(id, func(c *Chat) error {
		c.Title = title
		return nil
	})
	return c.Meta, err
}

// Append adds messages. The first user message also names a chat that still has the default title.
func (s *Store) Append(id string, msgs ...Message) (Chat, error) {
	for _, m := range msgs {
		if len(m.Content)+len(m.Reasoning) > MaxContent {
			return Chat{}, ErrTooLarge
		}
		if m.Role != "user" && m.Role != "assistant" {
			return Chat{}, ErrInvalid
		}
	}
	return s.update(id, func(c *Chat) error {
		if c.Title == DefaultTitle && len(c.Messages) == 0 && len(msgs) > 0 && msgs[0].Role == "user" && !msgs[0].IsLocal() {
			if t, err := CleanTitle(TitleFrom(msgs[0].Content)); err == nil {
				c.Title = t
			}
		}
		c.Messages = append(c.Messages, msgs...)
		return nil
	})
}

// Delete removes the chat file.
func (s *Store) Delete(id string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.metas[id]; !ok {
		return ErrNotFound
	}
	if err := os.Remove(s.path(id)); err != nil && !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("delete chat: %w", err)
	}
	delete(s.metas, id)
	s.deleteMetaCacheLocked(id)
	s.gen.Add(1)
	return nil
}

func (s *Store) update(id string, change func(*Chat) error) (Chat, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.metas[id]; !ok {
		return Chat{}, ErrNotFound
	}
	c, err := s.read(id)
	if err != nil {
		return Chat{}, err
	}
	if err := change(&c); err != nil {
		return Chat{}, err
	}
	c.Updated = s.now()
	if err := s.write(c); err != nil {
		return Chat{}, err
	}
	s.metas[id] = c.Meta
	s.recordMetaCacheLocked(c.Meta)
	return c, nil
}

func (s *Store) path(id string) string { return filepath.Join(s.dir, id+".json") }

func (s *Store) read(id string) (Chat, error) {
	if !idPattern.MatchString(id) {
		return Chat{}, ErrNotFound
	}
	data, err := os.ReadFile(s.path(id))
	if errors.Is(err, os.ErrNotExist) {
		return Chat{}, ErrNotFound
	}
	if err != nil {
		return Chat{}, fmt.Errorf("read chat: %w", err)
	}
	var c Chat
	if err := json.Unmarshal(data, &c); err != nil {
		return Chat{}, fmt.Errorf("chat %s is damaged: %w", id, err)
	}
	if c.ID != id {
		return Chat{}, fmt.Errorf("chat %s is damaged: it names itself %q", id, c.ID)
	}
	return c, nil
}

// write replaces the file atomically: a crash leaves the old or the new chat, never half of one.
func (s *Store) write(c Chat) error {
	s.gen.Add(1)
	data, err := json.MarshalIndent(c, "", " ")
	if err != nil {
		return err
	}
	if len(data) > MaxChatBytes {
		return ErrTooLarge
	}
	tmp, err := os.CreateTemp(s.dir, ".tmp-*") // mode 0600
	if err != nil {
		return fmt.Errorf("save chat: %w", err)
	}
	defer os.Remove(tmp.Name())
	if _, err := tmp.Write(data); err != nil {
		tmp.Close()
		return fmt.Errorf("save chat: %w", err)
	}
	if err := tmp.Sync(); err != nil {
		tmp.Close()
		return fmt.Errorf("save chat: %w", err)
	}
	if err := tmp.Close(); err != nil {
		return fmt.Errorf("save chat: %w", err)
	}
	if err := os.Rename(tmp.Name(), s.path(c.ID)); err != nil {
		return fmt.Errorf("save chat: %w", err)
	}
	return nil
}

func newID() (string, error) {
	var b [16]byte
	if _, err := rand.Read(b[:]); err != nil {
		return "", err
	}
	return hex.EncodeToString(b[:]), nil
}

// CleanTitle trims a title and refuses control characters and titles that are empty or too long.
func CleanTitle(t string) (string, error) {
	t = strings.TrimSpace(t)
	if t == "" || !utf8.ValidString(t) || utf8.RuneCountInString(t) > MaxTitle {
		return "", ErrInvalid
	}
	for _, r := range t {
		if unicode.IsControl(r) || unicode.Is(unicode.Cf, r) {
			return "", ErrInvalid
		}
	}
	return t, nil
}

// TitleFrom makes a title from the start of a message: whitespace collapsed, cut at a word before 60 runes.
func TitleFrom(text string) string {
	words := strings.FieldsFunc(text, func(r rune) bool {
		return unicode.IsSpace(r) || unicode.IsControl(r) || unicode.Is(unicode.Cf, r)
	})
	var b strings.Builder
	for _, w := range words {
		if b.Len() > 0 && utf8.RuneCountInString(b.String())+1+utf8.RuneCountInString(w) > 60 {
			break
		}
		if b.Len() > 0 {
			b.WriteByte(' ')
		}
		b.WriteString(w)
	}
	r := []rune(b.String())
	if len(r) > 60 {
		r = r[:60]
	}
	return string(r)
}

// ClipUTF8 shortens s to at most maxBytes without splitting a multi-byte UTF-8 rune.
// It reports whether any bytes were removed.
func ClipUTF8(s string, maxBytes int) (string, bool) {
	if maxBytes < 0 {
		maxBytes = 0
	}
	if len(s) <= maxBytes {
		return s, false
	}
	n := maxBytes
	for n > 0 && !utf8.RuneStart(s[n]) {
		n--
	}
	return s[:n], true
}

// ClipMessageToBudget trims m.Content and m.Reasoning on UTF-8 rune boundaries so
// len(m.Content)+len(m.Reasoning) <= limit, keeping Content ahead of Reasoning.
// When any bytes are trimmed, it sets m.Stopped = true and returns true.
func ClipMessageToBudget(m *Message, limit int) bool {
	if m == nil {
		return false
	}
	if limit < 0 {
		limit = 0
	}
	if len(m.Content)+len(m.Reasoning) <= limit {
		return false
	}
	content, cutContent := ClipUTF8(m.Content, limit)
	reasoning, cutReasoning := ClipUTF8(m.Reasoning, limit-len(content))
	m.Content = content
	m.Reasoning = reasoning
	if cutContent || cutReasoning {
		m.Stopped = true
		return true
	}
	return false
}

// Gen changes with every write or delete of a chat.
func (s *Store) Gen() uint64 { return s.gen.Load() }

// Stamp says which state of a chat the search index holds.
type Stamp struct {
	ID    string
	Title string
	Rev   string
}

// Stamps lists every chat with its last change.
func (s *Store) Stamps() []Stamp {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]Stamp, 0, len(s.metas))
	for _, m := range s.metas {
		out = append(out, Stamp{ID: m.ID, Title: m.Title, Rev: m.Updated.Format(time.RFC3339Nano) + "|" + m.Title})
	}
	return out
}
