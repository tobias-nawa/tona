// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"errors"
	"net/http"
	"path"
	"sort"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/engine"
)

// KnowledgeGraph is the normalized response of GET /api/knowledge/graph (#113).
type KnowledgeGraph struct {
	Available       bool               `json:"available"`
	LookbackEnabled bool               `json:"lookback_enabled"`
	Sessions        []KnowledgeSession `json:"sessions"`
	Nodes           []KnowledgeNode    `json:"nodes"`
	Edges           []KnowledgeEdge    `json:"edges"`
	Stats           KnowledgeStats     `json:"stats"`
}

// KnowledgeSession summarizes one live or persisted Lookback v2 session.
type KnowledgeSession struct {
	SessionID       string `json:"session_id"`
	UpdatedAt       int64  `json:"updated_at"`
	Persisted       bool   `json:"persisted"`
	EntryCount      int    `json:"entry_count"`
	ActiveCount     int    `json:"active_count"`
	SupersededCount int    `json:"superseded_count"`
}

// KnowledgeNode is one product/scope (ring 0), module/file (ring 1), or ledger entry (ring 2).
type KnowledgeNode struct {
	ID               string   `json:"id"`
	Type             string   `json:"type"` // product | module | entry
	Ring             int      `json:"ring"` // 0 | 1 | 2
	Kind             string   `json:"kind"` // scope | file | goal | rule | decision | fact | open_task | file_state
	Label            string   `json:"label"`
	Text             string   `json:"text,omitempty"`
	EntryID          string   `json:"entry_id,omitempty"`
	Status           string   `json:"status,omitempty"` // active | superseded | resolved
	Scope            string   `json:"scope,omitempty"`
	Reason           string   `json:"reason,omitempty"`
	ValidFrom        int      `json:"valid_from,omitempty"`
	ValidUntil       *int     `json:"valid_until,omitempty"`
	SupersededBy     string   `json:"superseded_by,omitempty"`
	SupersededByNode string   `json:"superseded_by_node,omitempty"`
	SessionID        string   `json:"session_id,omitempty"`
	Persisted        bool     `json:"persisted,omitempty"`
	UpdatedAt        int64    `json:"updated_at,omitempty"`
	Section          int      `json:"section,omitempty"`
	ParentID         string   `json:"parent_id,omitempty"`
	ProductID        string   `json:"product_id,omitempty"`
	Files            []string `json:"files,omitempty"`
	Anchors          []string `json:"anchors,omitempty"`
	Pinned           bool     `json:"pinned,omitempty"`
}

// KnowledgeEdge connects products, modules, entries, and bi-temporal replacements.
type KnowledgeEdge struct {
	ID     string `json:"id"`
	Source string `json:"source"`
	Target string `json:"target"`
	Kind   string `json:"kind"` // contains | attached_to | references | superseded_by
}

// KnowledgeStats holds deterministic summary counts for the graph header.
type KnowledgeStats struct {
	Sessions   int `json:"sessions"`
	Products   int `json:"products"`
	Modules    int `json:"modules"`
	Entries    int `json:"entries"`
	Active     int `json:"active"`
	Superseded int `json:"superseded"`
	Resolved   int `json:"resolved"`
}

func (s *api) knowledgeRoutes(mux *http.ServeMux) {
	mux.HandleFunc("GET /api/knowledge/graph", s.sessions.require(s.getKnowledgeGraph))
	mux.HandleFunc("POST /api/knowledge/ledger/item", s.sessions.require(s.postKnowledgeLedgerItem))
}

func (s *api) postKnowledgeLedgerItem(w http.ResponseWriter, r *http.Request) {
	if s.cfg.Engine == nil {
		writeError(w, http.StatusServiceUnavailable, "engine_offline", "Start the Tona engine before updating memory entries.")
		return
	}
	var req struct {
		Session string `json:"session"`
		ID      string `json:"id"`
		Action  string `json:"action"`
	}
	if !readJSON(w, r, &req) {
		return
	}
	req.Session = strings.TrimSpace(req.Session)
	req.ID = strings.TrimSpace(req.ID)
	req.Action = strings.ToLower(strings.TrimSpace(req.Action))
	if req.Session == "" || req.ID == "" || (req.Action != "pin" && req.Action != "unpin" && req.Action != "forget") {
		writeError(w, http.StatusBadRequest, "invalid_request", "Provide session, id, and action (pin, unpin, or forget).")
		return
	}
	res, err := s.cfg.Engine.MutateLedgerItem(r.Context(), req.Session, req.ID, req.Action)
	if err != nil {
		writeLedgerMutateError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func writeLedgerMutateError(w http.ResponseWriter, err error) {
	if errors.Is(err, engine.ErrNotRunning) {
		writeError(w, http.StatusServiceUnavailable, "engine_offline", "The Tona engine is not running.")
		return
	}
	var he *engine.HTTPError
	if errors.As(err, &he) && (he.Status == http.StatusBadRequest || he.Status == http.StatusNotFound || he.Status == http.StatusConflict) {
		writeError(w, he.Status, "ledger_update_rejected", "The memory entry could not be updated.")
		return
	}
	writeError(w, http.StatusBadGateway, "engine_error", "Could not update the knowledge ledger in the engine.")
}

func (s *api) getKnowledgeGraph(w http.ResponseWriter, r *http.Request) {
	if s.cfg.Engine == nil {
		writeJSON(w, http.StatusOK, emptyKnowledgeGraph(false, false))
		return
	}
	includePersisted := r.URL.Query().Get("include_persisted") != "0"
	resp, err := s.cfg.Engine.Ledger(r.Context(), includePersisted)
	if err != nil {
		if isLedgerGracefulError(err) {
			writeJSON(w, http.StatusOK, emptyKnowledgeGraph(false, false))
			return
		}
		writeError(w, http.StatusBadGateway, "engine_error", "Could not read knowledge ledger from the engine.")
		return
	}
	writeJSON(w, http.StatusOK, buildKnowledgeGraph(s.filterLocalLedger(resp)))
}

func isLedgerGracefulError(err error) bool {
	if errors.Is(err, engine.ErrNotRunning) {
		return true
	}
	var he *engine.HTTPError
	if errors.As(err, &he) {
		switch he.Status {
		case http.StatusNotFound, http.StatusMethodNotAllowed, http.StatusNotImplemented, http.StatusServiceUnavailable:
			return true
		}
	}
	return false
}

func emptyKnowledgeGraph(available, lookback bool) KnowledgeGraph {
	return KnowledgeGraph{
		Available:       available,
		LookbackEnabled: lookback,
		Sessions:        []KnowledgeSession{},
		Nodes:           []KnowledgeNode{},
		Edges:           []KnowledgeEdge{},
	}
}

type graphBuilder struct {
	products map[string]KnowledgeNode
	modules  map[string]KnowledgeNode
	entries  map[string]KnowledgeNode
	edges    map[string]KnowledgeEdge
	sessions []KnowledgeSession
	stats    KnowledgeStats
}

func buildKnowledgeGraph(resp engine.LedgerResponse) KnowledgeGraph {
	gb := &graphBuilder{
		products: map[string]KnowledgeNode{},
		modules:  map[string]KnowledgeNode{},
		entries:  map[string]KnowledgeNode{},
		edges:    map[string]KnowledgeEdge{},
		sessions: make([]KnowledgeSession, 0, len(resp.Sessions)),
	}
	for _, sess := range resp.Sessions {
		gb.addSession(sess)
	}
	gb.wireSupersededEdges()
	return gb.finish(resp.LookbackEnabled)
}

func (gb *graphBuilder) addSession(sess engine.LedgerSession) {
	sum := KnowledgeSession{
		SessionID:  sess.SessionID,
		UpdatedAt:  sess.UpdatedAt,
		Persisted:  sess.Persisted,
		EntryCount: len(sess.Entries),
	}
	for _, e := range sess.Entries {
		status := normalizeEntryStatus(e.Status)
		switch status {
		case "superseded":
			sum.SupersededCount++
			gb.stats.Superseded++
		case "resolved":
			gb.stats.Resolved++
		default:
			sum.ActiveCount++
			gb.stats.Active++
		}
		gb.addEntry(sess, e, status)
	}
	gb.sessions = append(gb.sessions, sum)
	gb.stats.Sessions = len(gb.sessions)
}

func (gb *graphBuilder) addEntry(sess engine.LedgerSession, e engine.LedgerEntry, status string) {
	files := collectEntryFiles(e)
	scope := deriveScope(e, files, sess.SessionID)
	prodID := "product:" + scope
	gb.ensureProduct(prodID, scope)

	parentID := prodID
	for idx, f := range files {
		modID := "module:" + f
		gb.ensureModule(modID, f, prodID, scope)
		if idx == 0 {
			parentID = modID
		}
	}

	nodeID := entryNodeID(sess.SessionID, e.ID)
	kind := normalizeEntryKind(e.Kind)
	node := KnowledgeNode{
		ID:         nodeID,
		Type:       "entry",
		Ring:       2,
		Kind:       kind,
		Label:      shortLabel(e.ID, e.Text),
		Text:       strings.TrimSpace(e.Text),
		EntryID:    e.ID,
		Status:     status,
		Scope:      scope,
		Reason:     strings.TrimSpace(e.Reason),
		ValidFrom:  e.ValidFrom,
		ValidUntil: e.ValidUntil,
		SessionID:  sess.SessionID,
		Persisted:  sess.Persisted,
		UpdatedAt:  sess.UpdatedAt,
		Section:    e.Section,
		ParentID:   parentID,
		ProductID:  prodID,
		Files:      files,
		Anchors:    cleanAnchors(e.Anchor, e.Anchors),
		Pinned:     e.Pinned,
	}
	if e.SupersededBy != nil && strings.TrimSpace(*e.SupersededBy) != "" {
		node.SupersededBy = strings.TrimSpace(*e.SupersededBy)
		node.SupersededByNode = entryNodeID(sess.SessionID, node.SupersededBy)
	}
	gb.entries[nodeID] = node
	gb.addEdge(parentID, nodeID, "attached_to")
	for _, f := range files[min(1, len(files)):] {
		gb.addEdge("module:"+f, nodeID, "references")
	}
}

func (gb *graphBuilder) ensureProduct(prodID, scope string) {
	if _, ok := gb.products[prodID]; ok {
		return
	}
	gb.products[prodID] = KnowledgeNode{
		ID:    prodID,
		Type:  "product",
		Ring:  0,
		Kind:  "scope",
		Label: scope,
		Scope: scope,
	}
}

func (gb *graphBuilder) ensureModule(modID, filePath, prodID, scope string) {
	if _, ok := gb.modules[modID]; !ok {
		gb.modules[modID] = KnowledgeNode{
			ID:        modID,
			Type:      "module",
			Ring:      1,
			Kind:      "file",
			Label:     path.Base(filePath),
			Text:      filePath,
			Scope:     scope,
			ParentID:  prodID,
			ProductID: prodID,
			Files:     []string{filePath},
		}
	}
	gb.addEdge(prodID, modID, "contains")
}

func (gb *graphBuilder) addEdge(source, target, kind string) {
	id := kind + ":" + source + "->" + target
	if _, ok := gb.edges[id]; ok {
		return
	}
	gb.edges[id] = KnowledgeEdge{ID: id, Source: source, Target: target, Kind: kind}
}

func (gb *graphBuilder) wireSupersededEdges() {
	for id, n := range gb.entries {
		if n.SupersededByNode == "" {
			continue
		}
		if _, exists := gb.entries[n.SupersededByNode]; exists {
			gb.addEdge(id, n.SupersededByNode, "superseded_by")
		}
	}
}

func (gb *graphBuilder) finish(lookback bool) KnowledgeGraph {
	nodes := make([]KnowledgeNode, 0, len(gb.products)+len(gb.modules)+len(gb.entries))
	for _, m := range []map[string]KnowledgeNode{gb.products, gb.modules, gb.entries} {
		keys := sortedKeys(m)
		for _, k := range keys {
			nodes = append(nodes, m[k])
		}
	}
	edgeKeys := sortedEdgeKeys(gb.edges)
	edges := make([]KnowledgeEdge, 0, len(edgeKeys))
	for _, k := range edgeKeys {
		edges = append(edges, gb.edges[k])
	}
	sort.Slice(gb.sessions, func(i, j int) bool {
		if gb.sessions[i].UpdatedAt != gb.sessions[j].UpdatedAt {
			return gb.sessions[i].UpdatedAt > gb.sessions[j].UpdatedAt
		}
		return gb.sessions[i].SessionID < gb.sessions[j].SessionID
	})
	gb.stats.Products = len(gb.products)
	gb.stats.Modules = len(gb.modules)
	gb.stats.Entries = len(gb.entries)
	return KnowledgeGraph{
		Available:       true,
		LookbackEnabled: lookback,
		Sessions:        gb.sessions,
		Nodes:           nodes,
		Edges:           edges,
		Stats:           gb.stats,
	}
}

func entryNodeID(sessionID, entryID string) string {
	return "entry:" + sessionID + ":" + entryID
}

func normalizeEntryStatus(s string) string {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "superseded":
		return "superseded"
	case "resolved":
		return "resolved"
	default:
		return "active"
	}
}

func normalizeEntryKind(k string) string {
	switch strings.ToLower(strings.TrimSpace(k)) {
	case "goal", "rule", "decision", "fact", "open_task", "file_state":
		return strings.ToLower(strings.TrimSpace(k))
	default:
		return "fact"
	}
}

func deriveScope(e engine.LedgerEntry, files []string, sessionID string) string {
	if sc := strings.TrimSpace(e.Scope); sc != "" {
		return sc
	}
	if len(files) > 0 {
		parts := strings.Split(strings.TrimPrefix(files[0], "/"), "/")
		if len(parts) >= 2 {
			return parts[0] + "/" + parts[1]
		}
		if parts[0] != "" {
			return parts[0]
		}
	}
	if len(sessionID) >= 8 {
		return "session-" + sessionID[:8]
	}
	return "general"
}

func collectEntryFiles(e engine.LedgerEntry) []string {
	seen := map[string]bool{}
	var out []string
	add := func(cand string) {
		cand = strings.TrimSpace(strings.ReplaceAll(cand, "\\", "/"))
		if cand == "" || seen[cand] {
			return
		}
		seen[cand] = true
		out = append(out, cand)
	}
	for _, f := range e.Files {
		add(f)
	}
	if looksLikeFilePath(e.Anchor) {
		add(e.Anchor)
	}
	for _, a := range e.Anchors {
		if looksLikeFilePath(a) {
			add(a)
		}
	}
	return out
}

func looksLikeFilePath(s string) bool {
	s = strings.TrimSpace(s)
	if s == "" || strings.ContainsAny(s, " \t\n") {
		return false
	}
	if strings.Contains(s, "/") {
		return true
	}
	ext := strings.ToLower(path.Ext(s))
	switch ext {
	case ".go", ".cpp", ".cc", ".c", ".h", ".hpp", ".js", ".ts", ".css", ".html", ".py", ".md", ".json", ".toml", ".sql":
		return true
	}
	return false
}

func cleanAnchors(primary string, list []string) []string {
	seen := map[string]bool{}
	var out []string
	for _, cand := range append([]string{primary}, list...) {
		cand = strings.TrimSpace(cand)
		if cand != "" && !seen[cand] {
			seen[cand] = true
			out = append(out, cand)
		}
	}
	return out
}

func shortLabel(entryID, text string) string {
	clean := strings.Join(strings.Fields(text), " ")
	runes := []rune(clean)
	if len(runes) > 40 {
		clean = strings.TrimSpace(string(runes[:39])) + "…"
	}
	if entryID != "" && clean != "" {
		return entryID + " · " + clean
	}
	if clean != "" {
		return clean
	}
	return entryID
}

func sortedKeys(m map[string]KnowledgeNode) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}

func sortedEdgeKeys(m map[string]KnowledgeEdge) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}
