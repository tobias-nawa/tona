// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package migrate

import (
	"database/sql"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func TestOpenSQLiteCreatesPermissionsPragmasAndMigrates(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "nested", "dbdir")
	dbPath := filepath.Join(dir, "store.db")

	steps := []Step{
		{
			Version: 1,
			Name:    "create_items",
			Up: func(tx *sql.Tx) error {
				_, err := tx.Exec(`CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT NOT NULL)`)
				return err
			},
		},
	}
	opts := OpenOptions{
		TxLock: "immediate",
		Pragmas: []string{
			"busy_timeout(5000)",
			"journal_mode(WAL)",
			"synchronous(NORMAL)",
			"foreign_keys(ON)",
		},
		MaxOpenConns: 2,
	}

	db, err := OpenSQLite(dbPath, opts, steps)
	if err != nil {
		t.Fatalf("OpenSQLite: %v", err)
	}
	defer func() { _ = db.Close() }()

	var mode string
	if err := db.QueryRow(`PRAGMA journal_mode`).Scan(&mode); err != nil || !strings.EqualFold(mode, "wal") {
		t.Fatalf("journal_mode = (%q, %v), want wal", mode, err)
	}
	var fk int
	if err := db.QueryRow(`PRAGMA foreign_keys`).Scan(&fk); err != nil || fk != 1 {
		t.Fatalf("foreign_keys = (%d, %v), want 1", fk, err)
	}
	var ver int
	if err := db.QueryRow(`PRAGMA user_version`).Scan(&ver); err != nil || ver != 1 {
		t.Fatalf("user_version = (%d, %v), want 1", ver, err)
	}
	if db.Stats().MaxOpenConnections != 2 {
		t.Fatalf("MaxOpenConnections = %d, want 2", db.Stats().MaxOpenConnections)
	}

	if runtime.GOOS != "windows" {
		if info, err := os.Stat(dir); err != nil || info.Mode().Perm() != 0o700 {
			t.Fatalf("dir mode = (%o, %v), want 0700", info.Mode().Perm(), err)
		}
		if info, err := os.Stat(dbPath); err != nil || info.Mode().Perm() != 0o600 {
			t.Fatalf("db mode = (%o, %v), want 0600", info.Mode().Perm(), err)
		}
	}
}

func TestOpenSQLiteTightensLooseExistingPermissions(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("POSIX mode bits are not enforced on Windows")
	}
	dir := filepath.Join(t.TempDir(), "loose")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	dbPath := filepath.Join(dir, "loose.db")
	if err := os.WriteFile(dbPath, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	db, err := OpenSQLite(dbPath, OpenOptions{Pragmas: []string{"journal_mode(WAL)"}}, nil)
	if err != nil {
		t.Fatalf("OpenSQLite: %v", err)
	}
	defer func() { _ = db.Close() }()

	if info, err := os.Stat(dir); err != nil || info.Mode().Perm() != 0o700 {
		t.Fatalf("dir mode = (%o, %v), want 0700", info.Mode().Perm(), err)
	}
	if info, err := os.Stat(dbPath); err != nil || info.Mode().Perm() != 0o600 {
		t.Fatalf("db mode = (%o, %v), want 0600", info.Mode().Perm(), err)
	}
}

func TestOpenSQLiteMemoryAndMigrationFailure(t *testing.T) {
	steps := []Step{
		{
			Version: 1,
			Name:    "init",
			Up: func(tx *sql.Tx) error {
				_, err := tx.Exec(`CREATE TABLE kv (k TEXT PRIMARY KEY, v TEXT)`)
				return err
			},
		},
	}
	db, err := OpenSQLite(":memory:", OpenOptions{Pragmas: []string{"foreign_keys(ON)"}}, steps)
	if err != nil {
		t.Fatalf("OpenSQLite(:memory:): %v", err)
	}
	defer func() { _ = db.Close() }()
	if _, err := db.Exec(`INSERT INTO kv (k, v) VALUES ('a', 'b')`); err != nil {
		t.Fatalf("insert into :memory: table: %v", err)
	}

	boom := errors.New("boom")
	badSteps := []Step{
		{
			Version: 1,
			Name:    "failing_step",
			Up:      func(*sql.Tx) error { return boom },
		},
	}
	badDB, err := OpenSQLite(filepath.Join(t.TempDir(), "fail.db"), OpenOptions{}, badSteps)
	if !errors.Is(err, boom) || badDB != nil {
		t.Fatalf("expected wrapped boom error and nil db, got db=%v err=%v", badDB, err)
	}

	if _, err := OpenSQLite("   ", OpenOptions{}, nil); err == nil {
		t.Fatal("expected error for empty database path")
	}
}
