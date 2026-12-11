// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package migrate

import (
	"database/sql"
	"errors"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"strings"

	_ "modernc.org/sqlite" // register the SQLite driver for OpenSQLite callers
)

// OpenOptions configures OpenSQLite connection parameters and SQLite PRAGMAs.
type OpenOptions struct {
	TxLock       string   // optional _txlock mode (for example "immediate")
	Pragmas      []string // SQLite _pragma directives (for example "journal_mode(WAL)")
	MaxOpenConns int      // connection pool cap; defaults to 4 for files and 1 for ":memory:"
}

// BuildSQLiteDSN constructs a SQLite file: URI from dbPath, an optional _txlock mode, and _pragma directives.
func BuildSQLiteDSN(dbPath, txLock string, pragmas ...string) string {
	q := url.Values{}
	if strings.TrimSpace(txLock) != "" {
		q.Set("_txlock", strings.TrimSpace(txLock))
	}
	for _, p := range pragmas {
		if strings.TrimSpace(p) != "" {
			q.Add("_pragma", p)
		}
	}
	return SQLiteDSN(dbPath, q.Encode())
}

// OpenSQLite ensures parent directory (0700) and file (0600) permissions for file-backed databases, opens SQLite
// with opts, applies steps via Run when non-empty (closing db on error), and tightens DB/WAL/SHM permissions.
func OpenSQLite(path string, opts OpenOptions, steps []Step) (*sql.DB, error) {
	trimmed := strings.TrimSpace(path)
	if trimmed == "" {
		return nil, errors.New("migrate: empty database path")
	}
	isMem := trimmed == ":memory:"
	if !isMem {
		if err := prepareDBFile(trimmed); err != nil {
			return nil, err
		}
	}
	dsn := BuildSQLiteDSN(trimmed, opts.TxLock, opts.Pragmas...)
	db, err := sql.Open("sqlite", dsn)
	if err != nil {
		return nil, fmt.Errorf("migrate: open sqlite: %w", err)
	}
	maxConns := opts.MaxOpenConns
	if maxConns <= 0 {
		if isMem {
			maxConns = 1
		} else {
			maxConns = 4
		}
	}
	db.SetMaxOpenConns(maxConns)
	if len(steps) > 0 {
		if err := Run(db, trimmed, steps); err != nil {
			_ = db.Close()
			return nil, err
		}
	}
	if !isMem {
		TightenDBPermissions(trimmed)
	}
	return db, nil
}

// TightenDBPermissions enforces 0600 permissions on dbPath and its WAL/SHM sidecars on Unix systems.
func TightenDBPermissions(dbPath string) {
	if runtime.GOOS == "windows" {
		return
	}
	trimmed := strings.TrimSpace(dbPath)
	if trimmed == "" || trimmed == ":memory:" {
		return
	}
	for _, suffix := range []string{"", "-wal", "-shm"} {
		_ = os.Chmod(trimmed+suffix, 0o600)
	}
}

func prepareDBFile(dbPath string) error {
	dir := filepath.Dir(dbPath)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return fmt.Errorf("migrate: create database directory: %w", err)
	}
	if runtime.GOOS != "windows" {
		_ = os.Chmod(dir, 0o700)
	}
	f, err := os.OpenFile(dbPath, os.O_RDWR|os.O_CREATE, 0o600)
	if err != nil {
		return fmt.Errorf("migrate: open database file: %w", err)
	}
	_ = f.Close()
	TightenDBPermissions(dbPath)
	return nil
}
