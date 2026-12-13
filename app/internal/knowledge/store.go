// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package knowledge

import (
	"database/sql"
	"errors"
	"fmt"
	"strings"
	"time"
)

// ExtractedEntity is one candidate entity produced from a workspace item.
type ExtractedEntity struct {
	Slug    string
	Name    string
	Kind    string
	Summary string
	Excerpt string
}

// ExtractedEdge is one candidate labeled relation produced from a workspace item.
type ExtractedEdge struct {
	FromSlug string
	ToSlug   string
	Label    string
	Weight   float64
}

// SourceContribution is the full set of entities and edges extracted from one shared workspace item.
type SourceContribution struct {
	SourceKind      string
	WatermarkBucket string // optional bucket for meta watermark (defaults to SourceKind)
	SourceID        string
	SourceLabel     string
	Watermark       string
	Entities        []ExtractedEntity
	Edges           []ExtractedEdge
}

// ApplyContribution atomically replaces all graph contributions of one workspace item.
func (s *Store) ApplyContribution(c SourceContribution) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	tx, err := s.db.Begin()
	if err != nil {
		return err
	}
	defer func() { _ = tx.Rollback() }()

	now := time.Now().UTC().Format(time.RFC3339)
	bucket := c.WatermarkBucket
	if bucket == "" {
		bucket = c.SourceKind
	}
	affected, err := clearContributionBucketsTx(tx, c.SourceKind, bucket, c.SourceID)
	if err != nil {
		return err
	}
	idBySlug, err := writeContributionEntitiesTx(tx, c, affected, now)
	if err != nil {
		return err
	}
	for _, edge := range c.Edges {
		if err := upsertEdgeTx(tx, edge, idBySlug, c.SourceKind, c.SourceID, now); err != nil {
			return err
		}
	}
	if err := cleanupOrphansTx(tx, affected, now); err != nil {
		return err
	}
	if c.Watermark != "" {
		if _, err := tx.Exec(`INSERT INTO meta(k, v) VALUES(?, ?) ON CONFLICT(k) DO UPDATE SET v = excluded.v`,
			watermarkKey(bucket, c.SourceID), c.Watermark); err != nil {
			return err
		}
	}
	_, _ = tx.Exec(`INSERT INTO meta(k, v) VALUES('updated_at', ?) ON CONFLICT(k) DO UPDATE SET v = excluded.v`, now)
	return tx.Commit()
}

func clearContributionBucketsTx(tx *sql.Tx, srcKind, bucket, srcID string) (map[string]bool, error) {
	affected, err := clearSourceTx(tx, srcKind, srcID)
	if err != nil || bucket == srcKind {
		return affected, err
	}
	more, err := clearSourceTx(tx, bucket, srcID)
	if err != nil {
		return nil, err
	}
	for id := range more {
		affected[id] = true
	}
	return affected, nil
}

func writeContributionEntitiesTx(tx *sql.Tx, c SourceContribution, affected map[string]bool, now string) (map[string]string, error) {
	idBySlug := make(map[string]string, len(c.Entities))
	for _, ent := range c.Entities {
		id, err := upsertEntityTx(tx, ent, now)
		if err != nil {
			return nil, err
		}
		idBySlug[ent.Slug] = id
		affected[id] = true
		excerpt := strings.TrimSpace(ent.Excerpt)
		if excerpt == "" {
			excerpt = ent.Summary
		}
		if _, err := tx.Exec(`
			INSERT INTO sources(entity_id, source_kind, source_id, source_label, excerpt, updated_at)
			VALUES(?, ?, ?, ?, ?, ?)
			ON CONFLICT(entity_id, source_kind, source_id) DO UPDATE SET
				source_label = excluded.source_label,
				excerpt = excluded.excerpt,
				updated_at = excluded.updated_at`,
			id, c.SourceKind, c.SourceID, c.SourceLabel, excerpt, now); err != nil {
			return nil, err
		}
	}
	return idBySlug, nil
}

// PurgeSource immediately removes all contributions of a deleted or local-scoped item and scrubs orphans.
func (s *Store) PurgeSource(sourceKind, sourceID string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	tx, err := s.db.Begin()
	if err != nil {
		return err
	}
	defer func() { _ = tx.Rollback() }()

	now := time.Now().UTC().Format(time.RFC3339)
	affected, err := clearSourceTx(tx, sourceKind, sourceID)
	if err != nil {
		return err
	}
	if err := cleanupOrphansTx(tx, affected, now); err != nil {
		return err
	}
	if _, err := tx.Exec(`DELETE FROM meta WHERE k = ?`, watermarkKey(sourceKind, sourceID)); err != nil {
		return err
	}
	_, _ = tx.Exec(`INSERT INTO meta(k, v) VALUES('updated_at', ?) ON CONFLICT(k) DO UPDATE SET v = excluded.v`, now)
	if err := tx.Commit(); err != nil {
		return err
	}
	_, _ = s.db.Exec("PRAGMA wal_checkpoint(TRUNCATE)")
	return nil
}

// PurgeSourceID removes any source rows matching sourceID across all compatible kinds.
func (s *Store) PurgeSourceID(sourceID string, kinds ...string) error {
	for _, k := range kinds {
		if err := s.PurgeSource(k, sourceID); err != nil {
			return err
		}
	}
	return nil
}

func clearSourceTx(tx *sql.Tx, sourceKind, sourceID string) (map[string]bool, error) {
	affected := map[string]bool{}
	rows, err := tx.Query(`SELECT entity_id FROM sources WHERE source_kind = ? AND source_id = ?`, sourceKind, sourceID)
	if err != nil {
		return nil, err
	}
	for rows.Next() {
		var id string
		if rows.Scan(&id) == nil {
			affected[id] = true
		}
	}
	if err := rows.Close(); err != nil {
		return nil, err
	}
	if _, err := tx.Exec(`DELETE FROM sources WHERE source_kind = ? AND source_id = ?`, sourceKind, sourceID); err != nil {
		return nil, err
	}
	if _, err := tx.Exec(`DELETE FROM edge_sources WHERE source_kind = ? AND source_id = ?`, sourceKind, sourceID); err != nil {
		return nil, err
	}
	return affected, nil
}

func upsertEntityTx(tx *sql.Tx, ent ExtractedEntity, now string) (string, error) {
	id := "ent:" + ent.Slug
	kind := NormalizeKind(ent.Kind)
	var curKind, curName, curSummary string
	err := tx.QueryRow(`SELECT kind, name, summary FROM entities WHERE id = ?`, id).Scan(&curKind, &curName, &curSummary)
	if errors.Is(err, sql.ErrNoRows) {
		_, err = tx.Exec(`INSERT INTO entities(id, slug, name, kind, summary, pinned, updated_at) VALUES(?, ?, ?, ?, ?, 0, ?)`,
			id, ent.Slug, ent.Name, kind, ent.Summary, now)
		return id, err
	}
	if err != nil {
		return "", err
	}
	nextKind := curKind
	if kindPriority(kind) > kindPriority(curKind) {
		nextKind = kind
	}
	nextName := curName
	if len(ent.Name) > len(curName) && strings.EqualFold(ent.Name, curName) {
		nextName = ent.Name
	}
	nextSummary := pickSummary(curSummary, ent.Summary)
	_, err = tx.Exec(`UPDATE entities SET name = ?, kind = ?, summary = ?, updated_at = ? WHERE id = ?`,
		nextName, nextKind, nextSummary, now, id)
	return id, err
}

func upsertEdgeTx(tx *sql.Tx, e ExtractedEdge, idBySlug map[string]string, srcKind, srcID, now string) error {
	fromID := idBySlug[e.FromSlug]
	toID := idBySlug[e.ToSlug]
	if fromID == "" || toID == "" || fromID == toID {
		return nil
	}
	label := strings.TrimSpace(e.Label)
	if label == "" {
		label = "related to"
	}
	weight := e.Weight
	if weight <= 0 {
		weight = 1.0
	}
	if _, err := tx.Exec(`
		INSERT OR IGNORE INTO edge_sources(from_id, to_id, label, source_kind, source_id)
		VALUES(?, ?, ?, ?, ?)`, fromID, toID, label, srcKind, srcID); err != nil {
		return err
	}
	_, err := tx.Exec(`
		INSERT INTO edges(from_id, to_id, label, weight, updated_at)
		VALUES(?, ?, ?, ?, ?)
		ON CONFLICT(from_id, to_id, label) DO UPDATE SET
			weight = MAX(edges.weight, excluded.weight),
			updated_at = excluded.updated_at`, fromID, toID, label, weight, now)
	return err
}

func cleanupOrphansTx(tx *sql.Tx, affected map[string]bool, now string) error {
	if _, err := tx.Exec(`
		DELETE FROM edges WHERE NOT EXISTS (
			SELECT 1 FROM edge_sources es
			WHERE es.from_id = edges.from_id AND es.to_id = edges.to_id AND es.label = edges.label
		)`); err != nil {
		return err
	}
	if _, err := tx.Exec(`
		DELETE FROM entities WHERE NOT EXISTS (
			SELECT 1 FROM sources s WHERE s.entity_id = entities.id
		)`); err != nil {
		return err
	}
	for id := range affected {
		var best string
		err := tx.QueryRow(`
			SELECT excerpt FROM sources WHERE entity_id = ? AND excerpt != ''
			ORDER BY length(excerpt) DESC, updated_at DESC LIMIT 1`, id).Scan(&best)
		if err == nil {
			_, _ = tx.Exec(`UPDATE entities SET summary = ?, updated_at = ? WHERE id = ?`, strings.TrimSpace(best), now, id)
		} else if errors.Is(err, sql.ErrNoRows) {
			_, _ = tx.Exec(`UPDATE entities SET summary = '', updated_at = ? WHERE id = ?`, now, id)
		}
	}
	return nil
}

// TogglePin flips the pinned bit on one entity and returns the updated entity.
func (s *Store) TogglePin(id string) (Entity, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	var resolved string
	var pinned int
	err := s.db.QueryRow(`SELECT id, pinned FROM entities WHERE id = ? OR slug = ?`, id, id).Scan(&resolved, &pinned)
	if errors.Is(err, sql.ErrNoRows) {
		return Entity{}, ErrNotFound
	}
	if err != nil {
		return Entity{}, err
	}
	next := 1
	if pinned != 0 {
		next = 0
	}
	now := time.Now().UTC().Format(time.RFC3339)
	if _, err := s.db.Exec(`UPDATE entities SET pinned = ?, updated_at = ? WHERE id = ?`, next, now, resolved); err != nil {
		return Entity{}, err
	}
	detail, err := s.entityDetailLocked(resolved)
	return detail.Entity, err
}

// SetPinnedBySlugs restores pinned state for a set of slugs after a rebuild.
func (s *Store) SetPinnedBySlugs(slugs []string) error {
	if len(slugs) == 0 {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, slug := range slugs {
		_, _ = s.db.Exec(`UPDATE entities SET pinned = 1 WHERE slug = ?`, slug)
	}
	return nil
}

// Reset wipes all knowledge tables and truncates the WAL so deleted text never remains on disk.
func (s *Store) Reset() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	tx, err := s.db.Begin()
	if err != nil {
		return err
	}
	defer func() { _ = tx.Rollback() }()
	for _, tbl := range []string{"edge_sources", "sources", "edges", "entities", "meta"} {
		if _, err := tx.Exec("DELETE FROM " + tbl); err != nil {
			return fmt.Errorf("reset %s: %w", tbl, err)
		}
	}
	if err := tx.Commit(); err != nil {
		return err
	}
	_, _ = s.db.Exec("PRAGMA wal_checkpoint(TRUNCATE)")
	return nil
}

// SetWatermark persists one watermark directly (used when an item yields zero entities).
func (s *Store) SetWatermark(prefix, itemID, rev string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	_, err := s.db.Exec(`INSERT INTO meta(k, v) VALUES(?, ?) ON CONFLICT(k) DO UPDATE SET v = excluded.v`,
		watermarkKey(prefix, itemID), rev)
	return err
}

// SetMeta stores one key-value pair in the meta table.
func (s *Store) SetMeta(k, v string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	_, err := s.db.Exec(`INSERT INTO meta(k, v) VALUES(?, ?) ON CONFLICT(k) DO UPDATE SET v = excluded.v`, k, v)
	return err
}

// DeleteMeta removes one key from the meta table.
func (s *Store) DeleteMeta(k string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	_, err := s.db.Exec(`DELETE FROM meta WHERE k = ?`, k)
	return err
}

// Checkpoint flushes and truncates the SQLite WAL so deleted data does not linger on disk.
func (s *Store) Checkpoint() {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.db != nil {
		_, _ = s.db.Exec("PRAGMA wal_checkpoint(TRUNCATE)")
	}
}
