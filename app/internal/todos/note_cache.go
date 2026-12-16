// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package todos

import (
	"errors"
	"fmt"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/tobias-nawa/tona/app/internal/notes"
)

type parsedNoteTodo struct {
	id          string
	title       string
	dueDate     string
	listName    string
	done        bool
	sourceRef   string
	sourceLabel string
	excerpt     string
}

type cachedNotePage struct {
	rev   string
	items []parsedNoteTodo
}

const defaultNoteRescanTTL = 30 * time.Second

type noteTodoCache struct {
	mu       sync.Mutex
	store    *notes.Store
	gen      uint64
	valid    bool
	lastScan time.Time
	pages    map[string]cachedNotePage
}

func newNoteTodoCache() *noteTodoCache {
	return &noteTodoCache{pages: map[string]cachedNotePage{}}
}

func (c *noteTodoCache) reset() {
	c.mu.Lock()
	c.store = nil
	c.gen = 0
	c.valid = false
	c.lastScan = time.Time{}
	c.pages = map[string]cachedNotePage{}
	c.mu.Unlock()
}

// scan returns all shared note checkbox todos, refreshing notes on Gen() advance, TTL expiry, or forced rescan.
func (c *noteTodoCache) scan(ns *notes.Store, now time.Time, force bool, ttl time.Duration) ([]Todo, error) {
	if ns == nil {
		return nil, nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	gen := ns.Gen()
	expired := ttl > 0 && (c.lastScan.IsZero() || !now.Before(c.lastScan.Add(ttl)))
	if force || !c.valid || c.store != ns || c.gen != gen || expired {
		if err := c.refreshLocked(ns, gen, now); err != nil {
			return nil, err
		}
	}
	return materializeNoteTodos(c.pages, now), nil
}

func (c *noteTodoCache) refreshLocked(ns *notes.Store, gen uint64, now time.Time) error {
	stamps, err := ns.Stamps()
	if err != nil {
		return err
	}
	sameStore := c.store == ns
	next := make(map[string]cachedNotePage, len(stamps))
	for _, st := range stamps {
		if sameStore {
			if prev, ok := c.pages[st.Path]; ok && prev.rev == st.Rev {
				next[st.Path] = prev
				continue
			}
		}
		text, err := ns.ReadSharedText(st.Path)
		if err != nil {
			if errors.Is(err, notes.ErrNotFound) || errors.Is(err, os.ErrNotExist) {
				continue
			}
			return err
		}
		next[st.Path] = cachedNotePage{
			rev:   st.Rev,
			items: parseNoteCheckboxes(st.Path, pageBaseName(st.Path), text),
		}
	}
	c.store = ns
	c.gen = gen
	c.valid = true
	c.lastScan = now
	c.pages = next
	return nil
}

func (s *Store) noteRescanDueLocked(now time.Time) bool {
	ttl := s.effectiveNoteRescanTTL()
	return ttl > 0 && (s.virtSync.lastReconcile.IsZero() || !now.Before(s.virtSync.lastReconcile.Add(ttl)))
}

func materializeNoteTodos(pages map[string]cachedNotePage, now time.Time) []Todo {
	var out []Todo
	for _, pg := range pages {
		for _, item := range pg.items {
			out = append(out, item.toTodo(now))
		}
	}
	return out
}

func (p parsedNoteTodo) toTodo(now time.Time) Todo {
	bucket, label := BucketForDate(p.dueDate, now)
	return Todo{
		ID:          p.id,
		Title:       p.title,
		DueDate:     p.dueDate,
		DueBucket:   bucket,
		DueLabel:    label,
		ListName:    p.listName,
		Done:        p.done,
		Subtasks:    []Subtask{},
		SourceKind:  SourceNote,
		SourceRef:   p.sourceRef,
		SourceLabel: p.sourceLabel,
		Excerpt:     p.excerpt,
		Scope:       ScopeShared,
		CreatedAt:   now,
		UpdatedAt:   now,
	}
}

func pageBaseName(pagePath string) string {
	if idx := strings.LastIndex(pagePath, "/"); idx >= 0 {
		return pagePath[idx+1:]
	}
	return pagePath
}

func parseNoteCheckboxes(pagePath, pageName, text string) []parsedNoteTodo {
	lines := strings.Split(strings.ReplaceAll(text, "\r\n", "\n"), "\n")
	inFence := false
	start := skipFrontmatter(lines)
	// Note names may be longer than the list-name input limit; clients echo the name back.
	defaultList := truncateRunes(topFolderOf(pagePath), MaxListName)
	var out []parsedNoteTodo
	for i := start; i < len(lines); i++ {
		trimmed := strings.TrimSpace(lines[i])
		if strings.HasPrefix(trimmed, "```") || strings.HasPrefix(trimmed, "~~~") {
			inFence = !inFence
			continue
		}
		if inFence {
			continue
		}
		m := reCheckboxLine.FindStringSubmatch(lines[i])
		if len(m) != 5 {
			continue
		}
		title := cleanSpaces(m[4])
		if title == "" {
			continue
		}
		lineNo := i + 1
		out = append(out, parsedNoteTodo{
			id:          noteTodoID(pagePath, lineNo),
			title:       truncateRunes(title, MaxTitle),
			dueDate:     inlineISODate(title),
			listName:    defaultList,
			done:        m[2] == "x" || m[2] == "X",
			sourceRef:   fmt.Sprintf("%s#%d", pagePath, lineNo),
			sourceLabel: "Note · " + pageName,
			excerpt:     noteExcerpt(lines, i, pagePath),
		})
	}
	return out
}
