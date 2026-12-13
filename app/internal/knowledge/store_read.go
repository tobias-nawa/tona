// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package knowledge

import (
	"database/sql"
	"errors"
	"sort"
	"strings"
	"time"
)

// Graph returns filtered entities, edges connecting visible entities, and aggregate counts.
func (s *Store) Graph(kind, query string) (GraphResponse, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	all, err := s.listEntitiesLocked()
	if err != nil {
		return GraphResponse{}, err
	}
	stats := GraphStats{
		Total:  len(all),
		ByKind: map[string]int{KindOrg: 0, KindPerson: 0, KindSystem: 0, KindDecision: 0, KindTopic: 0},
	}
	for _, e := range all {
		stats.ByKind[e.Kind]++
	}
	_ = s.db.QueryRow(`SELECT count(*) FROM sources`).Scan(&stats.Sources)
	_ = s.db.QueryRow(`SELECT v FROM meta WHERE k = 'updated_at'`).Scan(&stats.UpdatedAt)

	filterKind := strings.ToLower(strings.TrimSpace(kind))
	if filterKind == "all" {
		filterKind = ""
	}
	q := strings.ToLower(strings.TrimSpace(query))

	visible := make([]Entity, 0, len(all))
	visSet := make(map[string]bool, len(all))
	for _, e := range all {
		if filterKind != "" && e.Kind != filterKind {
			continue
		}
		if q != "" && !entityMatchesQuery(e, q) {
			continue
		}
		visible = append(visible, e)
		visSet[e.ID] = true
	}

	edges, err := s.listEdgesLocked(visSet)
	if err != nil {
		return GraphResponse{}, err
	}
	stats.Visible = len(visible)
	stats.Edges = len(edges)
	return GraphResponse{Entities: visible, Edges: edges, Stats: stats}, nil
}

func (s *Store) listEntitiesLocked() ([]Entity, error) {
	rows, err := s.db.Query(`
		SELECT e.id, e.slug, e.name, e.kind, e.summary, e.pinned, e.updated_at,
		       (SELECT count(*) FROM sources s WHERE s.entity_id = e.id) AS src_cnt
		FROM entities e
		ORDER BY e.pinned DESC, src_cnt DESC, lower(e.name) ASC`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := []Entity{}
	for rows.Next() {
		var e Entity
		var pinned int
		if err := rows.Scan(&e.ID, &e.Slug, &e.Name, &e.Kind, &e.Summary, &pinned, &e.UpdatedAt, &e.SourceCount); err != nil {
			return nil, err
		}
		e.Pinned = pinned != 0
		out = append(out, e)
	}
	return out, rows.Err()
}

func (s *Store) listEdgesLocked(vis map[string]bool) ([]Edge, error) {
	rows, err := s.db.Query(`SELECT from_id, to_id, label, weight, updated_at FROM edges ORDER BY weight DESC, from_id ASC, to_id ASC`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := []Edge{}
	for rows.Next() {
		var e Edge
		if err := rows.Scan(&e.FromID, &e.ToID, &e.Label, &e.Weight, &e.UpdatedAt); err != nil {
			return nil, err
		}
		if vis == nil || (vis[e.FromID] && vis[e.ToID]) {
			out = append(out, e)
		}
	}
	return out, rows.Err()
}

// EntityByID returns full details, connections, and grounded sources for one entity.
func (s *Store) EntityByID(id string) (EntityDetail, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.entityDetailLocked(id)
}

func (s *Store) entityDetailLocked(id string) (EntityDetail, error) {
	var e Entity
	var pinned int
	err := s.db.QueryRow(`
		SELECT e.id, e.slug, e.name, e.kind, e.summary, e.pinned, e.updated_at,
		       (SELECT count(*) FROM sources s WHERE s.entity_id = e.id)
		FROM entities e WHERE e.id = ? OR e.slug = ?`, id, id).
		Scan(&e.ID, &e.Slug, &e.Name, &e.Kind, &e.Summary, &pinned, &e.UpdatedAt, &e.SourceCount)
	if errors.Is(err, sql.ErrNoRows) {
		return EntityDetail{}, ErrNotFound
	}
	if err != nil {
		return EntityDetail{}, err
	}
	e.Pinned = pinned != 0
	conns, err := s.connectionsLocked(e.ID)
	if err != nil {
		return EntityDetail{}, err
	}
	srcs, err := s.entitySourcesLocked(e.ID)
	if err != nil {
		return EntityDetail{}, err
	}
	return EntityDetail{Entity: e, Connections: conns, Sources: srcs}, nil
}

func (s *Store) connectionsLocked(entityID string) ([]Connection, error) {
	rows, err := s.db.Query(`
		SELECT 'out', ed.label, ed.weight, en.id, en.name, en.kind
		FROM edges ed JOIN entities en ON en.id = ed.to_id
		WHERE ed.from_id = ?
		UNION ALL
		SELECT 'in', ed.label, ed.weight, en.id, en.name, en.kind
		FROM edges ed JOIN entities en ON en.id = ed.from_id
		WHERE ed.to_id = ?`, entityID, entityID)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := []Connection{}
	for rows.Next() {
		var c Connection
		if err := rows.Scan(&c.Direction, &c.Label, &c.Weight, &c.EntityID, &c.Name, &c.Kind); err != nil {
			return nil, err
		}
		out = append(out, c)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Weight != out[j].Weight {
			return out[i].Weight > out[j].Weight
		}
		return strings.ToLower(out[i].Name) < strings.ToLower(out[j].Name)
	})
	return out, rows.Err()
}

func (s *Store) entitySourcesLocked(entityID string) ([]SourceRef, error) {
	rows, err := s.db.Query(`
		SELECT entity_id, source_kind, source_id, source_label, excerpt, updated_at
		FROM sources WHERE entity_id = ? ORDER BY updated_at DESC, source_label ASC`, entityID)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := []SourceRef{}
	for rows.Next() {
		var r SourceRef
		if err := rows.Scan(&r.EntityID, &r.SourceKind, &r.SourceID, &r.SourceLabel, &r.Excerpt, &r.UpdatedAt); err != nil {
			return nil, err
		}
		r.TargetKind = inferTargetKind(r.SourceKind, r.SourceID)
		out = append(out, r)
	}
	return out, rows.Err()
}

// PinnedSlugs returns slugs currently marked pinned.
func (s *Store) PinnedSlugs() ([]string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	rows, err := s.db.Query(`SELECT slug FROM entities WHERE pinned = 1`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []string
	for rows.Next() {
		var slug string
		if rows.Scan(&slug) == nil {
			out = append(out, slug)
		}
	}
	return out, rows.Err()
}

// Export returns a full snapshot of entities, edges, and grounded sources.
func (s *Store) Export() (ExportPayload, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	entities, err := s.listEntitiesLocked()
	if err != nil {
		return ExportPayload{}, err
	}
	edges, err := s.listEdgesLocked(nil)
	if err != nil {
		return ExportPayload{}, err
	}
	rows, err := s.db.Query(`SELECT entity_id, source_kind, source_id, source_label, excerpt, updated_at FROM sources ORDER BY entity_id, source_kind, source_id`)
	if err != nil {
		return ExportPayload{}, err
	}
	defer rows.Close()
	srcs := []SourceRef{}
	for rows.Next() {
		var r SourceRef
		if err := rows.Scan(&r.EntityID, &r.SourceKind, &r.SourceID, &r.SourceLabel, &r.Excerpt, &r.UpdatedAt); err != nil {
			return ExportPayload{}, err
		}
		r.TargetKind = inferTargetKind(r.SourceKind, r.SourceID)
		srcs = append(srcs, r)
	}
	return ExportPayload{
		Version:    schemaVersion,
		ExportedAt: time.Now().UTC().Format(time.RFC3339),
		Entities:   entities,
		Edges:      edges,
		Sources:    srcs,
	}, rows.Err()
}

// Watermarks returns all saved item watermarks for a source kind prefix.
func (s *Store) Watermarks(prefix string) (map[string]string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	keyPrefix := "wm:" + prefix + ":"
	rows, err := s.db.Query(`SELECT k, v FROM meta WHERE k LIKE ? ESCAPE '\'`, escapeLike(keyPrefix)+"%")
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := map[string]string{}
	for rows.Next() {
		var k, v string
		if rows.Scan(&k, &v) == nil {
			out[strings.TrimPrefix(k, keyPrefix)] = v
		}
	}
	return out, rows.Err()
}

// Meta reads one key from the meta table, returning ("", nil) when absent.
func (s *Store) Meta(k string) (string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	var v string
	err := s.db.QueryRow(`SELECT v FROM meta WHERE k = ?`, k).Scan(&v)
	if errors.Is(err, sql.ErrNoRows) {
		return "", nil
	}
	return v, err
}

func watermarkKey(kind, id string) string { return "wm:" + kind + ":" + id }

func entityMatchesQuery(e Entity, q string) bool {
	return strings.Contains(strings.ToLower(e.Name), q) ||
		strings.Contains(strings.ToLower(e.Summary), q) ||
		strings.Contains(strings.ToLower(e.Kind), q)
}

func pickSummary(cur, cand string) string {
	cur, cand = strings.TrimSpace(cur), strings.TrimSpace(cand)
	if cur == "" {
		return cand
	}
	if len(cand) > len(cur)+20 && len(cur) < 120 {
		return cand
	}
	return cur
}

func inferTargetKind(sourceKind, sourceID string) string {
	if sourceKind != SourceAudio {
		return sourceKind
	}
	if strings.HasPrefix(sourceID, "doc_") {
		return SourceDocument
	}
	if isHex32(sourceID) {
		return SourceFile
	}
	return SourceNote
}

func isHex32(s string) bool {
	if len(s) != 32 {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')) {
			return false
		}
	}
	return true
}
