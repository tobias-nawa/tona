// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package backup

import (
	"bytes"
	"crypto/rand"
	"database/sql"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/migrate"
	_ "modernc.org/sqlite"
)

var sqliteMagic = []byte("SQLite format 3\x00")

func isSQLiteFile(path string) bool {
	if !strings.EqualFold(filepath.Ext(path), ".db") {
		return false
	}
	f, err := os.Open(path)
	if err != nil {
		return false
	}
	defer f.Close()
	var head [16]byte
	if _, err := io.ReadFull(f, head[:]); err != nil {
		return false
	}
	return bytes.Equal(head[:], sqliteMagic)
}

func buildSQLiteDSN(absPath string) string {
	return buildSQLiteDSNWithQuery(absPath, "_pragma=busy_timeout(5000)")
}

func buildReadOnlySQLiteDSN(absPath string) string {
	return buildSQLiteDSNWithQuery(absPath, "mode=ro&immutable=1&_pragma=query_only(ON)&_pragma=busy_timeout(5000)")
}

func buildSQLiteDSNWithQuery(absPath, rawQuery string) string {
	return migrate.SQLiteDSN(absPath, rawQuery)
}

// SnapshotSQLite creates a consistent point-in-time copy of a live SQLite database using VACUUM INTO.
// The source database can stay open in WAL mode while the snapshot runs.
func SnapshotSQLite(srcPath, dstPath string) error {
	absSrc, err := filepath.Abs(srcPath)
	if err != nil {
		return fmt.Errorf("resolve sqlite source: %w", err)
	}
	absDst, err := filepath.Abs(dstPath)
	if err != nil {
		return fmt.Errorf("resolve sqlite target: %w", err)
	}
	if err := os.MkdirAll(filepath.Dir(absDst), 0o700); err != nil {
		return fmt.Errorf("create snapshot parent: %w", err)
	}
	// VACUUM INTO fails if the destination file already exists.
	if err := os.Remove(absDst); err != nil && !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("clear snapshot target: %w", err)
	}
	db, err := sql.Open("sqlite", buildSQLiteDSN(absSrc))
	if err != nil {
		return fmt.Errorf("open sqlite %s: %w", filepath.Base(srcPath), err)
	}
	db.SetMaxOpenConns(1)
	_, execErr := db.Exec(`VACUUM INTO ?`, absDst)
	closeErr := db.Close()
	if execErr != nil {
		_ = os.Remove(absDst)
		return fmt.Errorf("snapshot sqlite %s: %w", filepath.Base(srcPath), execErr)
	}
	if closeErr != nil {
		return fmt.Errorf("close sqlite %s: %w", filepath.Base(srcPath), closeErr)
	}
	if runtime.GOOS != "windows" {
		_ = os.Chmod(absDst, 0o600)
	}
	return nil
}

// CheckSQLiteIntegrity runs PRAGMA integrity_check strictly read-only against a standalone SQLite database file.
func CheckSQLiteIntegrity(dbPath string) error {
	absPath, err := filepath.Abs(dbPath)
	if err != nil {
		return fmt.Errorf("resolve sqlite path: %w", err)
	}
	db, err := sql.Open("sqlite", buildReadOnlySQLiteDSN(absPath))
	if err != nil {
		return fmt.Errorf("open sqlite %s: %w", filepath.Base(dbPath), err)
	}
	db.SetMaxOpenConns(1)
	rows, err := db.Query(`PRAGMA integrity_check`)
	if err != nil {
		_ = db.Close()
		return fmt.Errorf("integrity_check %s: %w", filepath.Base(dbPath), err)
	}
	var results []string
	for rows.Next() {
		var line string
		if scanErr := rows.Scan(&line); scanErr != nil {
			_ = rows.Close()
			_ = db.Close()
			return fmt.Errorf("scan integrity_check %s: %w", filepath.Base(dbPath), scanErr)
		}
		results = append(results, line)
	}
	rowsErr := rows.Err()
	_ = rows.Close()
	_ = db.Close()
	if rowsErr != nil {
		return fmt.Errorf("read integrity_check %s: %w", filepath.Base(dbPath), rowsErr)
	}
	if len(results) != 1 || results[0] != "ok" {
		return fmt.Errorf("%w: sqlite %s failed integrity check (%s)", ErrCorruptArchive, filepath.Base(dbPath), strings.Join(results, "; "))
	}
	return nil
}

// rotateWorkspaceEpochs replaces workspace_epoch in sync.db (and legacy todos.db when present)
// so mobile sync clients detect backup restores and rollbacks and perform a clean full resync.
func rotateWorkspaceEpochs(dataDir string) error {
	for _, name := range []string{"sync.db", "todos.db"} {
		if err := rotateWorkspaceEpochIfPresent(filepath.Join(dataDir, name)); err != nil {
			return err
		}
	}
	return nil
}

// rotateWorkspaceEpochIfPresent replaces workspace_epoch in dbPath's sync_meta table with a fresh UUIDv4
// so mobile sync clients detect backup restores and rollbacks and perform a clean full resync.
func rotateWorkspaceEpochIfPresent(dbPath string) error {
	info, err := os.Lstat(dbPath)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil || !info.Mode().IsRegular() {
		return err
	}
	absPath, err := filepath.Abs(dbPath)
	if err != nil {
		return err
	}
	db, err := sql.Open("sqlite", buildSQLiteDSN(absPath))
	if err != nil {
		return fmt.Errorf("open %s for epoch rotation: %w", filepath.Base(dbPath), err)
	}
	db.SetMaxOpenConns(1)
	defer func() { _ = db.Close() }()

	var hasTable int
	if err := db.QueryRow(`SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='sync_meta'`).Scan(&hasTable); err != nil {
		return fmt.Errorf("check sync_meta table: %w", err)
	}
	if hasTable == 0 {
		return nil
	}
	epoch, err := newEpochUUID()
	if err != nil {
		return err
	}
	if _, err := db.Exec(
		`INSERT INTO sync_meta (key, value) VALUES ('workspace_epoch', ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value`,
		epoch,
	); err != nil {
		return fmt.Errorf("rotate workspace_epoch: %w", err)
	}
	_, _ = db.Exec(`PRAGMA wal_checkpoint(TRUNCATE)`)
	return nil
}

func newEpochUUID() (string, error) {
	var b [16]byte
	if _, err := rand.Read(b[:]); err != nil {
		return "", err
	}
	b[6] = (b[6] & 0x0f) | 0x40
	b[8] = (b[8] & 0x3f) | 0x80
	return fmt.Sprintf("%08x-%04x-%04x-%04x-%012x", b[0:4], b[4:6], b[6:8], b[8:10], b[10:16]), nil
}
