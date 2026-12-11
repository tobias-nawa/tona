// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Package index is the one local search index of tona-app (#48): SQLite with two FTS5 tables over the same chunks, a
// trigram table for substrings, identifiers and quoted phrases and a porter table for words in prose. The index is
// derived data: it is rebuilt from the notes and chats whenever it is missing or its schema version differs.
package index

import (
	"database/sql"
	"database/sql/driver"
	"errors"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"
	"unicode"

	"modernc.org/sqlite"
)

// schemaVersion is stored in PRAGMA user_version; a file with another version is deleted and built again.
const schemaVersion = 1

// defaultPurgeDelay coalesces bursts of Replace edits into one FTS5 optimize + WAL truncate.
const defaultPurgeDelay = 1500 * time.Millisecond

// Kinds of source an index holds.
const (
	KindNote     = "note"
	KindChat     = "chat"
	KindDocument = "document"
	KindSource   = "source"
	KindCode     = "code"
)

func init() {
	// SQLite's lower() folds ASCII only; the short-word path needs it for every script.
	sqlite.MustRegisterDeterministicScalarFunction("ulower", 1, func(_ *sqlite.FunctionContext, args []driver.Value) (driver.Value, error) {
		s, ok := args[0].(string)
		if !ok {
			return args[0], nil
		}
		return strings.Map(unicode.ToLower, s), nil
	})
}

// The FTS5 tables are contentless with contentless_delete, so a delete is a row delete (no copy of the text stays in the
// tables) and a trigger keeps them in step with chunks; INSERT OR REPLACE and never a bare INSERT, so an update does not
// leave the old row behind.
const ddl = `
CREATE TABLE chunks(
  id INTEGER PRIMARY KEY, kind TEXT NOT NULL, src TEXT NOT NULL, ord INTEGER NOT NULL,
  loc TEXT NOT NULL, title TEXT NOT NULL, body TEXT NOT NULL);
CREATE INDEX chunks_src ON chunks(kind, src, ord);
CREATE TABLE docs(kind TEXT NOT NULL, src TEXT NOT NULL, ver TEXT NOT NULL, PRIMARY KEY(kind, src)) WITHOUT ROWID;
CREATE VIRTUAL TABLE tri USING fts5(title, body, content='', contentless_delete=1, tokenize='trigram', detail=full);
CREATE VIRTUAL TABLE por USING fts5(title, body, content='', contentless_delete=1,
  tokenize='porter unicode61 remove_diacritics 2');
INSERT INTO tri(tri, rank) VALUES('secure-delete', 1);
INSERT INTO por(por, rank) VALUES('secure-delete', 1);
CREATE TRIGGER chunks_ai AFTER INSERT ON chunks BEGIN
  INSERT OR REPLACE INTO tri(rowid, title, body) VALUES(new.id, new.title, new.body);
  INSERT OR REPLACE INTO por(rowid, title, body) VALUES(new.id, new.title, new.body);
END;
CREATE TRIGGER chunks_au AFTER UPDATE OF title, body ON chunks BEGIN
  INSERT OR REPLACE INTO tri(rowid, title, body) VALUES(new.id, new.title, new.body);
  INSERT OR REPLACE INTO por(rowid, title, body) VALUES(new.id, new.title, new.body);
END;
CREATE TRIGGER chunks_ad AFTER DELETE ON chunks BEGIN
  DELETE FROM tri WHERE rowid = old.id;
  DELETE FROM por WHERE rowid = old.id;
END;
`

// Index is safe for concurrent use.
type Index struct {
	db         *sql.DB
	path       string
	mu         sync.Mutex // one writer at a time; readers run beside it (WAL)
	dirty      bool       // text was replaced since the last purge
	purging    bool       // a background purge is running or queued
	closed     bool
	purgeDelay time.Duration
	purgeTimer *time.Timer
	purgeCount int
	wg         sync.WaitGroup
	semantic   []Arm
}

// Open opens the index at path (mode 0600, as it holds note and chat text) and builds it new when the file is missing,
// unreadable or of another schema version.
func Open(path string) (*Index, error) {
	ix, err := openFile(path)
	if err == nil {
		return ix, nil
	}
	var stale *staleError
	if !errors.As(err, &stale) {
		return nil, err
	}
	removeFiles(path)
	return openFile(path)
}

type staleError struct{ reason string }

func (e *staleError) Error() string { return "index is stale: " + e.reason }

func removeFiles(path string) {
	for _, suffix := range []string{"", "-wal", "-shm", "-journal"} {
		_ = os.Remove(path + suffix)
	}
}

// uriPath is the path part of a file: URI. A Windows path `C:\x\y` is `/C:/x/y` there; without the leading slash
// the driver reads `C:` as the authority of the URI.
func uriPath(path string) string {
	if path != "" && path != ":memory:" {
		if abs, err := filepath.Abs(path); err == nil {
			path = abs
		}
	}
	p := filepath.ToSlash(path)
	if len(p) >= 2 && p[1] == ':' {
		return "/" + p
	}
	return p
}

func openFile(path string) (*Index, error) {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, fmt.Errorf("index dir: %w", err)
	}
	if runtime.GOOS != "windows" {
		_ = os.Chmod(dir, 0o700)
	}
	f, err := os.OpenFile(path, os.O_RDWR|os.O_CREATE, 0o600)
	if err != nil {
		return nil, fmt.Errorf("index file: %w", err)
	}
	_ = f.Close()
	tightenIndexPerms(path)
	q := url.Values{}
	for _, p := range []string{"busy_timeout(5000)", "journal_mode(WAL)", "synchronous(NORMAL)", "secure_delete(1)"} {
		q.Add("_pragma", p)
	}
	dsn := (&url.URL{Scheme: "file", Path: uriPath(path), RawQuery: q.Encode()}).String()
	db, err := sql.Open("sqlite", dsn)
	if err != nil {
		return nil, fmt.Errorf("index: %w", err)
	}
	db.SetMaxOpenConns(4)
	// dirty from the start: a purge may have been pending when the app died, and one purge at start costs little
	ix := &Index{db: db, path: path, dirty: true, purgeDelay: defaultPurgeDelay}
	if err := ix.prepare(); err != nil {
		_ = db.Close()
		return nil, err
	}
	tightenIndexPerms(path)
	ix.mu.Lock()
	ix.kickPurgeLocked()
	ix.mu.Unlock()
	return ix, nil
}

func tightenIndexPerms(path string) {
	if runtime.GOOS == "windows" {
		return
	}
	for _, suffix := range []string{"", "-wal", "-shm"} {
		_ = os.Chmod(path+suffix, 0o600)
	}
}

func (ix *Index) prepare() error {
	var v int
	if err := ix.db.QueryRow("PRAGMA user_version").Scan(&v); err != nil {
		return &staleError{"not a database: " + err.Error()}
	}
	switch v {
	case schemaVersion:
		return nil
	case 0:
		var n int
		if err := ix.db.QueryRow("SELECT count(*) FROM sqlite_master").Scan(&n); err != nil || n != 0 {
			return &staleError{"unknown content"}
		}
		if _, err := ix.db.Exec(ddl); err != nil {
			return fmt.Errorf("index schema: %w", err)
		}
		_, err := ix.db.Exec(fmt.Sprintf("PRAGMA user_version = %d", schemaVersion))
		return err
	}
	return &staleError{fmt.Sprintf("schema version %d, want %d", v, schemaVersion)}
}

// Close purges what is pending and closes the file; the write-ahead log is gone after it.
func (ix *Index) Close() error {
	ix.mu.Lock()
	ix.closed = true
	if ix.purgeTimer != nil {
		ix.purgeTimer.Stop()
		ix.purgeTimer = nil
	}
	ix.mu.Unlock()
	ix.wg.Wait()
	ix.mu.Lock()
	defer ix.mu.Unlock()
	var perr error
	if ix.dirty {
		perr = ix.purgeLocked()
	}
	return errors.Join(perr, ix.db.Close())
}
