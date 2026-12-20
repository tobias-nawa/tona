// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package index

import (
	"context"
	"fmt"
	"log"
	"strings"
	"time"
)

// Chunk is one searchable piece of a source: Loc says where in it (a heading, a speaker), Body is the text.
type Chunk struct{ Loc, Body string }

// Doc is one source with its chunks. Ver changes whenever the source changes; the sync compares it.
type Doc struct {
	Kind, Src, Ver, Title string
	Chunks                []Chunk
}

// Replace swaps every chunk of a source for the new ones, in one transaction, and starts the background purge.
func (ix *Index) Replace(d Doc) error { return ix.replace(d, true) }

// ReplaceBatch replaces multiple sources inside one transaction without triggering per-document purges.
// Call Settle or Purge after the batch finishes.
func (ix *Index) ReplaceBatch(docs []Doc) error {
	if len(docs) == 0 {
		return nil
	}
	ix.mu.Lock()
	defer ix.mu.Unlock()
	tx, err := ix.db.BeginTx(context.Background(), nil)
	if err != nil {
		return err
	}
	defer func() { _ = tx.Rollback() }()
	for _, d := range docs {
		if _, err := tx.Exec("DELETE FROM chunks WHERE kind = ? AND src = ?", d.Kind, d.Src); err != nil {
			return err
		}
		for i, c := range d.Chunks {
			if _, err := tx.Exec("INSERT INTO chunks(kind, src, ord, loc, title, body) VALUES(?, ?, ?, ?, ?, ?)",
				d.Kind, d.Src, i, c.Loc, d.Title, c.Body); err != nil {
				return err
			}
		}
		if _, err := tx.Exec("INSERT OR REPLACE INTO docs(kind, src, ver) VALUES(?, ?, ?)", d.Kind, d.Src, d.Ver); err != nil {
			return err
		}
	}
	if err := tx.Commit(); err != nil {
		return err
	}
	ix.gen.Add(1)
	ix.dirty = true
	return nil
}

// IndexDocument indexes every page of a document under KindDocument so hits carry doc_id (Src) and page (Loc/Page).
func (ix *Index) IndexDocument(docID, ver, title string, pages []string) error {
	return ix.Replace(Doc{
		Kind:   KindDocument,
		Src:    docID,
		Ver:    ver,
		Title:  title,
		Chunks: PageChunks(pages),
	})
}

// RemoveDocument deletes a document's indexed chunks and purges immediately so deleted text never stays on disk.
func (ix *Index) RemoveDocument(docID string) error {
	return ix.Remove(KindDocument, docID)
}

// replace is Replace; a sync pass over many sources passes purge false and starts one purge at its end (Settle), because
// a purge per source made the first pass over 1,500 pages take three minutes.
func (ix *Index) replace(d Doc, purge bool) error {
	ix.mu.Lock()
	defer ix.mu.Unlock()
	tx, err := ix.db.BeginTx(context.Background(), nil)
	if err != nil {
		return err
	}
	defer func() { _ = tx.Rollback() }()
	if _, err := tx.Exec("DELETE FROM chunks WHERE kind = ? AND src = ?", d.Kind, d.Src); err != nil {
		return err
	}
	for i, c := range d.Chunks {
		if _, err := tx.Exec("INSERT INTO chunks(kind, src, ord, loc, title, body) VALUES(?, ?, ?, ?, ?, ?)",
			d.Kind, d.Src, i, c.Loc, d.Title, c.Body); err != nil {
			return err
		}
	}
	if _, err := tx.Exec("INSERT OR REPLACE INTO docs(kind, src, ver) VALUES(?, ?, ?)", d.Kind, d.Src, d.Ver); err != nil {
		return err
	}
	if err := tx.Commit(); err != nil {
		return err
	}
	// The old text of an edit is gone from the tables and zeroed in the pages (secure_delete); the segments of the
	// FTS tables are merged by a debounced background purge, so bursts of edits coalesce into one optimize pass.
	ix.gen.Add(1)
	ix.dirty = true
	if purge {
		ix.schedulePurgeLocked()
	}
	return nil
}

// Settle starts the background purge if text was replaced since the last one.
func (ix *Index) Settle() {
	ix.mu.Lock()
	defer ix.mu.Unlock()
	if ix.dirty {
		if ix.purgeTimer != nil {
			ix.purgeTimer.Stop()
			ix.purgeTimer = nil
		}
		ix.kickPurgeLocked()
	}
}

// schedulePurgeLocked debounces background purges for Replace bursts. The caller holds ix.mu.
func (ix *Index) schedulePurgeLocked() {
	if ix.closed {
		return
	}
	if ix.purgeDelay <= 0 {
		ix.kickPurgeLocked()
		return
	}
	if ix.purgeTimer != nil {
		ix.purgeTimer.Reset(ix.purgeDelay)
		return
	}
	ix.purgeTimer = time.AfterFunc(ix.purgeDelay, func() {
		ix.mu.Lock()
		defer ix.mu.Unlock()
		ix.purgeTimer = nil
		if ix.closed || !ix.dirty {
			return
		}
		ix.kickPurgeLocked()
	})
}

// kickPurgeLocked starts the background purge unless one is queued already (one at a time; an edit that arrives during a
// purge makes it run once more). The caller holds ix.mu.
func (ix *Index) kickPurgeLocked() {
	if ix.closed || ix.purging {
		return
	}
	ix.purging = true
	ix.wg.Add(1)
	go func() {
		defer ix.wg.Done()
		for {
			ix.mu.Lock()
			if !ix.dirty {
				ix.purging = false
				ix.mu.Unlock()
				return
			}
			if err := ix.purgeLocked(); err != nil {
				log.Printf("search index: %v", err)
				ix.dirty = false // the next edit tries again
			}
			ix.mu.Unlock()
		}
	}()
}

// Remove deletes sources and purges at once: the text must not stay in the file.
func (ix *Index) Remove(kind string, srcs ...string) error {
	if len(srcs) == 0 {
		return nil
	}
	ix.mu.Lock()
	defer ix.mu.Unlock()
	if ix.purgeTimer != nil {
		ix.purgeTimer.Stop()
		ix.purgeTimer = nil
	}
	tx, err := ix.db.BeginTx(context.Background(), nil)
	if err != nil {
		return err
	}
	defer func() { _ = tx.Rollback() }()
	for _, s := range srcs {
		if _, err := tx.Exec("DELETE FROM chunks WHERE kind = ? AND src = ?", kind, s); err != nil {
			return err
		}
		if _, err := tx.Exec("DELETE FROM docs WHERE kind = ? AND src = ?", kind, s); err != nil {
			return err
		}
	}
	if err := tx.Commit(); err != nil {
		return err
	}
	ix.gen.Add(1)
	return ix.purgeLocked()
}

// Purge merges the FTS segments and truncates the write-ahead log, so that no deleted or replaced text stays in a file.
func (ix *Index) Purge() error {
	ix.mu.Lock()
	defer ix.mu.Unlock()
	return ix.purgeLocked()
}

func (ix *Index) purgeLocked() error {
	if ix.purgeTimer != nil {
		ix.purgeTimer.Stop()
		ix.purgeTimer = nil
	}
	for _, t := range []string{"tri", "por"} {
		if _, err := ix.db.Exec(fmt.Sprintf("INSERT INTO %s(%s) VALUES('optimize')", t, t)); err != nil {
			return fmt.Errorf("index optimize: %w", err)
		}
	}
	rows, err := ix.db.Query("PRAGMA wal_checkpoint(TRUNCATE)")
	if err != nil {
		return fmt.Errorf("index checkpoint: %w", err)
	}
	for rows.Next() {
	}
	if err := rows.Close(); err != nil {
		return err
	}
	ix.dirty = false
	ix.purgeCount++
	return nil
}

// Dirty tells whether a purge is pending.
func (ix *Index) Dirty() bool {
	ix.mu.Lock()
	defer ix.mu.Unlock()
	return ix.dirty
}

// Versions returns the version of every source of a kind, for the sync.
func (ix *Index) Versions(kind string) (map[string]string, error) {
	rows, err := ix.db.Query("SELECT src, ver FROM docs WHERE kind = ?", kind)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := map[string]string{}
	for rows.Next() {
		var s, v string
		if err := rows.Scan(&s, &v); err != nil {
			return nil, err
		}
		out[s] = v
	}
	return out, rows.Err()
}

// Count returns the number of chunks, for tests and the measurement.
func (ix *Index) Count() (int, error) {
	var n int
	err := ix.db.QueryRow("SELECT count(*) FROM chunks").Scan(&n)
	return n, err
}

func placeholders(n int) string { return strings.TrimSuffix(strings.Repeat("?,", n), ",") }

// purgeRunning tells whether a background purge is queued or running, for tests.
func (ix *Index) purgeRunning() bool {
	ix.mu.Lock()
	defer ix.mu.Unlock()
	return ix.purging || ix.purgeTimer != nil
}

func (ix *Index) purges() int {
	ix.mu.Lock()
	defer ix.mu.Unlock()
	return ix.purgeCount
}
