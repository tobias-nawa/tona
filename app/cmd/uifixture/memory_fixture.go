// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
)

// The fake project memory of the engine (#1642): the calls of /tona/v1/memory with the answers of the contract. A
// scenario (POST /memory?scenario=NAME on the control port) fills it; the browser tests drive the page against it.

type memEntry struct {
	ID       string `json:"id"`
	Kind     string `json:"kind"`
	Text     string `json:"text"`
	Date     string `json:"date"`
	Strength string `json:"strength"`
	Session  string `json:"source_session,omitempty"`
	Status   string `json:"status"`
	Replaced string `json:"replaced,omitempty"`
}

type memProject struct {
	Key     string     `json:"key"`
	Name    string     `json:"name"`
	Path    string     `json:"path"`
	Enabled bool       `json:"enabled"`
	Entries []memEntry `json:"-"`
}

type memFixture struct {
	mu       sync.Mutex
	dir      string
	projects []*memProject
	deflt    bool
	// lookbackOff makes the answers say that Lookback is off, as the engine does when it runs with TONA_LOOKBACK=off
	lookbackOff bool
	next        int
	calls       []string
}

var memSecretRe = regexp.MustCompile(`(?i)(password|passwd|secret|token|api.?key)\s*(is|=|:)`)

func (m *memFixture) id() string {
	m.next++
	return fmt.Sprintf("e%d", m.next)
}

func (m *memFixture) project(name, path string, enabled bool) *memProject {
	p := &memProject{Key: fmt.Sprintf("key-%s-%d", name, len(m.projects)), Name: name, Path: path, Enabled: enabled}
	m.projects = append(m.projects, p)
	return p
}

func newEntry(kind, text, date, strength, session, replaced string) memEntry {
	return memEntry{Kind: kind, Text: text, Date: date, Strength: strength, Session: session, Status: "active", Replaced: replaced}
}

func (m *memFixture) add(p *memProject, e memEntry) {
	e.ID = m.id()
	p.Entries = append(p.Entries, e)
}

func (m *memFixture) folder(name string) string {
	path := filepath.Join(m.dir, name)
	_ = os.MkdirAll(path, 0o700)
	return path
}

func (m *memFixture) seedGarden(p *memProject) {
	m.add(p, newEntry("rule", "All text in the code is in English.", "2026-11-26", "sure", "s1", ""))
	m.add(p, newEntry("rule", "Ask before adding a new package.", "2026-12-02", "sure", "", ""))
	m.add(p, newEntry("decision", "The database is SQLite, because one file is easy to back up.", "2026-12-04", "sure", "s2", "The database is Postgres."))
	m.add(p, newEntry("decision", "The service port is 9143.", "2026-12-09", "sure", "s3", "The service port is 8080."))
	m.add(p, newEntry("fact", "The test server has 8 GB of memory.", "2026-12-12", "sure", "s4", ""))
	m.add(p, newEntry("dead_end", "Weather data from the old service: failed, it limits us to 50 requests a day.", "2026-12-15", "sure", "s5", ""))
	m.add(p, newEntry("decision", "Watering times are stored in UTC.", "2026-12-20", "noted", "s6", ""))
	m.add(p, newEntry("rule", "Prefer small functions.", "2026-12-21", "noted", "s7", ""))
}

func (m *memFixture) reset(scenario string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.projects, m.next, m.calls, m.deflt = nil, 0, nil, false
	m.lookbackOff = scenario == "lookback-off"
	if m.lookbackOff {
		scenario = "default"
	}
	switch scenario {
	case "none":
	case "off":
		g := m.project("garden-planner", m.folder("garden-planner"), false)
		m.add(g, newEntry("rule", "All text in the code is in English.", "2026-11-26", "sure", "", ""))
	case "off-empty":
		m.project("garden-planner", m.folder("garden-planner"), false)
	case "empty":
		m.project("garden-planner", m.folder("garden-planner"), true)
	case "many":
		g := m.project("garden-planner", m.folder("garden-planner"), true)
		long := strings.Repeat("A very long rule without any break that keeps going ", 12) + strings.Repeat("x", 120)
		kinds := []string{"rule", "decision", "fact", "dead_end"}
		for i := 0; i < 300; i++ {
			text := fmt.Sprintf("Entry %d of the long list: keep the lists readable.", i+1)
			if i%50 == 0 {
				text = long
			}
			m.add(g, newEntry(kinds[i%4], text, "2026-12-01", "sure", "", ""))
		}
	case "adopt":
		g := m.project("garden-planner", m.folder("garden-planner"), true)
		m.seedGarden(g)
		old := m.project("old-garden", filepath.Join(m.dir, "moved-away", "old-garden"), true)
		m.add(old, newEntry("rule", "Use tabs.", "2026-10-01", "sure", "", ""))
		m.add(old, newEntry("fact", "The old server is called nest.", "2026-10-02", "sure", "", ""))
	case "twins":
		a := m.project("app", m.folder("a/app"), true)
		m.add(a, newEntry("rule", "First rule.", "2026-12-01", "sure", "", ""))
		m.project("app", m.folder("b/app"), true)
	default:
		g := m.project("garden-planner", m.folder("garden-planner"), true)
		m.seedGarden(g)
		m.project("notes-app", m.folder("notes-app"), false)
	}
}

// dump lists every text the memory holds, so a test can prove that a deleted text is gone.
func (m *memFixture) dump() []string {
	m.mu.Lock()
	defer m.mu.Unlock()
	out := []string{}
	for _, p := range m.projects {
		for _, e := range p.Entries {
			out = append(out, e.Text, e.Replaced)
		}
	}
	return out
}

func (m *memFixture) find(key string) *memProject {
	for _, p := range m.projects {
		if p.Key == key {
			return p
		}
	}
	return nil
}

func memJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	if v != nil {
		_ = json.NewEncoder(w).Encode(v)
	}
}

func (m *memFixture) projectRows() []map[string]any {
	rows := []map[string]any{}
	for _, p := range m.projects {
		rows = append(rows, map[string]any{"key": p.Key, "name": p.Name, "path": p.Path, "enabled": p.Enabled, "entries": len(p.Entries)})
	}
	return rows
}

func (m *memFixture) detail(p *memProject) map[string]any {
	entries := p.Entries
	if entries == nil {
		entries = []memEntry{}
	}
	return map[string]any{"key": p.Key, "name": p.Name, "path": p.Path, "enabled": p.Enabled, "entries": entries,
		"lookback_enabled": !m.lookbackOff}
}

// handle answers /tona/v1/memory/... ; the first return value is false when the path is not a memory path.
func (m *memFixture) handle(w http.ResponseWriter, r *http.Request) bool {
	rest, ok := strings.CutPrefix(r.URL.Path, "/tona/v1/memory/")
	if !ok {
		return false
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	m.calls = append(m.calls, r.Method+" "+r.URL.Path)
	parts := strings.Split(rest, "/")
	if rest == "projects" && r.Method == http.MethodGet {
		memJSON(w, http.StatusOK, map[string]any{"default_enabled": m.deflt, "lookback_enabled": !m.lookbackOff, "projects": m.projectRows()})
		return true
	}
	if rest == "default" && r.Method == http.MethodPut {
		var b struct {
			Enabled bool `json:"enabled"`
		}
		_ = json.NewDecoder(r.Body).Decode(&b)
		m.deflt = b.Enabled
		for _, p := range m.projects {
			p.Enabled = b.Enabled
		}
		memJSON(w, http.StatusOK, map[string]bool{"enabled": m.deflt})
		return true
	}
	p := m.find(parts[0])
	if p == nil {
		memJSON(w, http.StatusNotFound, map[string]string{"message": "unknown project"})
		return true
	}
	m.route(w, r, p, parts)
	return true
}

func (m *memFixture) route(w http.ResponseWriter, r *http.Request, p *memProject, parts []string) {
	switch {
	case len(parts) == 1:
		m.project1(w, r, p)
	case parts[1] == "entries" && len(parts) == 2 && r.Method == http.MethodPost:
		m.postEntry(w, r, p)
	case parts[1] == "entries" && len(parts) == 3:
		m.entry(w, r, p, parts[2])
	case parts[1] == "preview" && r.Method == http.MethodPost:
		m.preview(w, r, p)
	case parts[1] == "adopt" && r.Method == http.MethodPost:
		m.adopt(w, r, p)
	default:
		memJSON(w, http.StatusNotFound, nil)
	}
}

func (m *memFixture) project1(w http.ResponseWriter, r *http.Request, p *memProject) {
	switch r.Method {
	case http.MethodGet:
		memJSON(w, http.StatusOK, m.detail(p))
	case http.MethodPut:
		var b struct {
			Enabled bool `json:"enabled"`
		}
		_ = json.NewDecoder(r.Body).Decode(&b)
		p.Enabled = b.Enabled
		memJSON(w, http.StatusOK, map[string]bool{"enabled": p.Enabled})
	case http.MethodDelete:
		for i, q := range m.projects {
			if q == p {
				m.projects = append(m.projects[:i], m.projects[i+1:]...)
				break
			}
		}
		w.WriteHeader(http.StatusNoContent)
	default:
		memJSON(w, http.StatusMethodNotAllowed, nil)
	}
}

func (m *memFixture) postEntry(w http.ResponseWriter, r *http.Request, p *memProject) {
	var b struct{ Kind, Text string }
	_ = json.NewDecoder(r.Body).Decode(&b)
	text := strings.TrimSpace(b.Text)
	switch {
	case text == "":
		memJSON(w, http.StatusUnprocessableEntity, map[string]string{"reason": "empty"})
	case memSecretRe.MatchString(text):
		memJSON(w, http.StatusUnprocessableEntity, map[string]string{"reason": "secret"})
	case len(text) > 500:
		memJSON(w, http.StatusUnprocessableEntity, map[string]string{"reason": "too_long"})
	default:
		m.add(p, newEntry(b.Kind, text, "2026-12-22", "sure", "", ""))
		memJSON(w, http.StatusCreated, p.Entries[len(p.Entries)-1])
	}
}

func (m *memFixture) entry(w http.ResponseWriter, r *http.Request, p *memProject, id string) {
	idx := -1
	for i, e := range p.Entries {
		if e.ID == id {
			idx = i
		}
	}
	if idx < 0 {
		memJSON(w, http.StatusNotFound, nil)
		return
	}
	switch r.Method {
	case http.MethodDelete:
		p.Entries = append(p.Entries[:idx], p.Entries[idx+1:]...)
		w.WriteHeader(http.StatusNoContent)
	case http.MethodPatch:
		var b struct{ Text, Strength string }
		_ = json.NewDecoder(r.Body).Decode(&b)
		if b.Strength == "sure" {
			p.Entries[idx].Strength = "sure"
		} else if memSecretRe.MatchString(b.Text) {
			memJSON(w, http.StatusUnprocessableEntity, map[string]string{"reason": "secret"})
			return
		} else {
			p.Entries[idx].Replaced, p.Entries[idx].Text = p.Entries[idx].Text, strings.TrimSpace(b.Text)
			p.Entries[idx].Date = "2026-12-22"
		}
		memJSON(w, http.StatusOK, p.Entries[idx])
	default:
		memJSON(w, http.StatusMethodNotAllowed, nil)
	}
}

func (m *memFixture) preview(w http.ResponseWriter, r *http.Request, p *memProject) {
	var b struct{ Text string }
	_ = json.NewDecoder(r.Body).Decode(&b)
	req := strings.ToLower(b.Text)
	uses := []map[string]string{}
	tokens := 0
	for _, e := range p.Entries {
		why := ""
		switch {
		case e.Status != "active":
		case e.Kind == "rule" && e.Strength == "sure":
			why = "always"
		default:
			for _, w := range strings.Fields(strings.ToLower(e.Text)) {
				if len(w) > 4 && strings.Contains(req, strings.Trim(w, ".,:")) {
					why = "match"
				}
			}
		}
		if why != "" {
			uses = append(uses, map[string]string{"id": e.ID, "why": why})
			tokens += len(e.Text)/4 + 8
		}
	}
	memJSON(w, http.StatusOK, map[string]any{"entries": uses, "tokens": tokens})
}

func (m *memFixture) adopt(w http.ResponseWriter, r *http.Request, p *memProject) {
	var b struct{ From string }
	_ = json.NewDecoder(r.Body).Decode(&b)
	old := m.find(b.From)
	if old == nil || old == p {
		memJSON(w, http.StatusNotFound, nil)
		return
	}
	for _, e := range old.Entries {
		e.ID = m.id()
		p.Entries = append(p.Entries, e)
	}
	for i, q := range m.projects {
		if q == old {
			m.projects = append(m.projects[:i], m.projects[i+1:]...)
			break
		}
	}
	memJSON(w, http.StatusOK, map[string]bool{"ok": true})
}

// memoryControl is POST /memory?scenario=NAME (fills the fake memory) and GET /memory (every text it holds and the calls
// it saw), on the control port.
func memoryControl(eng *fakeEngine, w http.ResponseWriter, r *http.Request) {
	if r.Method == http.MethodPost {
		eng.mem.reset(r.URL.Query().Get("scenario"))
		return
	}
	eng.mem.mu.Lock()
	calls := append([]string{}, eng.mem.calls...)
	eng.mem.mu.Unlock()
	memJSON(w, http.StatusOK, map[string]any{"texts": eng.mem.dump(), "calls": calls})
}
