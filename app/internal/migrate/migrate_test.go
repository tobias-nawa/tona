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

	_ "modernc.org/sqlite" // registers the sqlite driver for tests
)

func openTestDB(t *testing.T, dbPath string) *sql.DB {
	t.Helper()
	db, err := sql.Open("sqlite", dbPath+"?_pragma=journal_mode(WAL)&_pragma=busy_timeout(5000)&_pragma=foreign_keys(ON)")
	if err != nil {
		t.Fatalf("open sqlite %s: %v", dbPath, err)
	}
	db.SetMaxOpenConns(1)
	t.Cleanup(func() { _ = db.Close() })
	return db
}

func userVersion(t *testing.T, db *sql.DB) int {
	t.Helper()
	var v int
	if err := db.QueryRow("PRAGMA user_version").Scan(&v); err != nil {
		t.Fatalf("read user_version: %v", err)
	}
	return v
}

func findBackups(t *testing.T, dbPath string) []string {
	t.Helper()
	matches, err := filepath.Glob(dbPath + ".pre-migrate-*.bak")
	if err != nil {
		t.Fatalf("glob backups: %v", err)
	}
	return matches
}

func stepCreateItems() Step {
	return Step{
		Version: 1,
		Name:    "create_items",
		Up: func(tx *sql.Tx) error {
			_, err := tx.Exec(`CREATE TABLE IF NOT EXISTS items (id TEXT PRIMARY KEY, name TEXT NOT NULL)`)
			return err
		},
	}
}

func stepAddNotesColumn() Step {
	return Step{
		Version: 2,
		Name:    "add_notes_column",
		Up: func(tx *sql.Tx) error {
			return EnsureColumns(tx, "items", [][2]string{
				{"notes", "TEXT NOT NULL DEFAULT ''"},
			})
		},
	}
}

func TestFreshCreateAndIdempotentReopen(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "fresh.db")
	db := openTestDB(t, dbPath)

	steps := []Step{stepCreateItems()}
	if err := Run(db, dbPath, steps); err != nil {
		t.Fatalf("fresh Run failed: %v", err)
	}
	if got := userVersion(t, db); got != 1 {
		t.Fatalf("user_version = %d, want 1", got)
	}
	if backups := findBackups(t, dbPath); len(backups) != 0 {
		t.Fatalf("fresh DB should not create pre-migrate backups, got %v", backups)
	}

	// Re-running at current version must be a no-op and never invoke Up again.
	called := false
	reopenSteps := []Step{{
		Version: 1,
		Name:    "create_items",
		Up: func(*sql.Tx) error {
			called = true
			return nil
		},
	}}
	if err := Run(db, dbPath, reopenSteps); err != nil {
		t.Fatalf("idempotent Run failed: %v", err)
	}
	if called {
		t.Fatal("step 1 ran again on an already-migrated DB")
	}
	if backups := findBackups(t, dbPath); len(backups) != 0 {
		t.Fatalf("idempotent re-open created unexpected backups: %v", backups)
	}
}

func TestMultiStepUpgradeAndPreMigrateBackup(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "upgrade.db")
	db := openTestDB(t, dbPath)

	// Start at v1 and insert user data.
	if err := Run(db, dbPath, []Step{stepCreateItems()}); err != nil {
		t.Fatalf("v1 Run failed: %v", err)
	}
	if _, err := db.Exec(`INSERT INTO items(id, name) VALUES('k1', 'Alpha')`); err != nil {
		t.Fatalf("insert v1 row: %v", err)
	}

	// Upgrade v1 -> v2 -> v3.
	step3 := Step{
		Version: 3,
		Name:    "add_tags_table",
		Up: func(tx *sql.Tx) error {
			_, err := tx.Exec(`CREATE TABLE IF NOT EXISTS tags (item_id TEXT NOT NULL, tag TEXT NOT NULL)`)
			return err
		},
	}
	if err := Run(db, dbPath, []Step{stepCreateItems(), stepAddNotesColumn(), step3}); err != nil {
		t.Fatalf("v1->v3 upgrade failed: %v", err)
	}
	if got := userVersion(t, db); got != 3 {
		t.Fatalf("user_version = %d, want 3", got)
	}

	// Live DB must keep v1 rows and support v2/v3 schema.
	var name, notes string
	if err := db.QueryRow(`SELECT name, notes FROM items WHERE id = 'k1'`).Scan(&name, &notes); err != nil {
		t.Fatalf("query migrated row: %v", err)
	}
	if name != "Alpha" || notes != "" {
		t.Fatalf("unexpected row after upgrade: name=%q notes=%q", name, notes)
	}

	verifyV1Backup(t, dbPath)
}

func verifyV1Backup(t *testing.T, dbPath string) {
	t.Helper()
	// Exactly one pre-migrate backup for v1 must exist, with 0600 perms on POSIX and intact v1 data.
	backups := findBackups(t, dbPath)
	if len(backups) != 1 {
		t.Fatalf("want 1 backup, got %v", backups)
	}
	bakPath := backups[0]
	if !strings.Contains(filepath.Base(bakPath), ".pre-migrate-v1-") {
		t.Errorf("unexpected backup filename: %s", bakPath)
	}
	if runtime.GOOS != "windows" {
		info, err := os.Stat(bakPath)
		if err != nil {
			t.Fatalf("stat backup: %v", err)
		}
		if info.Mode().Perm() != 0o600 {
			t.Errorf("backup permissions = %o, want 0600", info.Mode().Perm())
		}
	}

	bakDB := openTestDB(t, bakPath)
	if got := userVersion(t, bakDB); got != 1 {
		t.Fatalf("backup user_version = %d, want 1", got)
	}
	var bakName string
	if err := bakDB.QueryRow(`SELECT name FROM items WHERE id = 'k1'`).Scan(&bakName); err != nil || bakName != "Alpha" {
		t.Fatalf("backup data mismatch: name=%q err=%v", bakName, err)
	}
}

func TestRollbackOnFailingStep(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "rollback.db")
	db := openTestDB(t, dbPath)

	if err := Run(db, dbPath, []Step{stepCreateItems()}); err != nil {
		t.Fatalf("v1 Run failed: %v", err)
	}
	if _, err := db.Exec(`INSERT INTO items(id, name) VALUES('k1', 'KeepMe')`); err != nil {
		t.Fatalf("insert row: %v", err)
	}

	boom := errors.New("simulated failure")
	failingV2 := Step{
		Version: 2,
		Name:    "broken_step",
		Up: func(tx *sql.Tx) error {
			if _, err := tx.Exec(`CREATE TABLE partial_table (x INTEGER)`); err != nil {
				return err
			}
			if _, err := tx.Exec(`UPDATE items SET name = 'Corrupted' WHERE id = 'k1'`); err != nil {
				return err
			}
			return boom
		},
	}
	err := Run(db, dbPath, []Step{stepCreateItems(), failingV2})
	if !errors.Is(err, boom) {
		t.Fatalf("expected boom error, got %v", err)
	}

	// Database must stay at v1 with all changes rolled back.
	if got := userVersion(t, db); got != 1 {
		t.Fatalf("user_version after rollback = %d, want 1", got)
	}
	var name string
	if err := db.QueryRow(`SELECT name FROM items WHERE id = 'k1'`).Scan(&name); err != nil || name != "KeepMe" {
		t.Fatalf("v1 data altered after rollback: name=%q err=%v", name, err)
	}
	var tbl string
	if err := db.QueryRow(`SELECT name FROM sqlite_master WHERE type='table' AND name='partial_table'`).Scan(&tbl); !errors.Is(err, sql.ErrNoRows) {
		t.Fatalf("partial_table should have been rolled back, got name=%q err=%v", tbl, err)
	}
}

func TestDowngradeRejectedWithErrSchemaTooNew(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "future.db")
	db := openTestDB(t, dbPath)

	if _, err := db.Exec(`PRAGMA user_version = 5`); err != nil {
		t.Fatalf("set future version: %v", err)
	}
	err := Run(db, dbPath, []Step{stepCreateItems(), stepAddNotesColumn()})
	if !errors.Is(err, ErrSchemaTooNew) {
		t.Fatalf("expected ErrSchemaTooNew, got %v", err)
	}
	if !strings.Contains(err.Error(), "newer version of Tona") {
		t.Errorf("error message should explain newer Tona version: %q", err.Error())
	}
	if got := userVersion(t, db); got != 5 {
		t.Fatalf("user_version changed on rejected downgrade: %d", got)
	}
	if backups := findBackups(t, dbPath); len(backups) != 0 {
		t.Fatalf("downgrade rejection should not create backups: %v", backups)
	}
}

func TestValidateStepsRejectsInvalidDefinitions(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "validate.db")
	db := openTestDB(t, dbPath)

	noop := func(*sql.Tx) error { return nil }
	cases := []struct {
		name  string
		db    *sql.DB
		steps []Step
	}{
		{"nil db", nil, []Step{stepCreateItems()}},
		{"empty steps", db, nil},
		{"starts at 0", db, []Step{{Version: 0, Name: "zero", Up: noop}}},
		{"starts at 2", db, []Step{{Version: 2, Name: "two", Up: noop}}},
		{"gap", db, []Step{{Version: 1, Name: "one", Up: noop}, {Version: 3, Name: "three", Up: noop}}},
		{"duplicate", db, []Step{{Version: 1, Name: "one", Up: noop}, {Version: 1, Name: "dup", Up: noop}}},
		{"empty name", db, []Step{{Version: 1, Name: "  ", Up: noop}}},
		{"nil Up", db, []Step{{Version: 1, Name: "one", Up: nil}}},
	}
	for _, tc := range cases {
		if err := Run(tc.db, dbPath, tc.steps); err == nil {
			t.Errorf("%s: expected validation error, got nil", tc.name)
		}
	}
}

func TestEnsureColumnsIsIdempotent(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "cols.db")
	db := openTestDB(t, dbPath)

	if err := Run(db, dbPath, []Step{stepCreateItems(), stepAddNotesColumn()}); err != nil {
		t.Fatalf("initial run failed: %v", err)
	}
	// Reset to v0 on an already-populated v2 schema and verify re-applying is idempotent.
	if _, err := db.Exec(`PRAGMA user_version = 0`); err != nil {
		t.Fatal(err)
	}
	if err := Run(db, dbPath, []Step{stepCreateItems(), stepAddNotesColumn()}); err != nil {
		t.Fatalf("idempotent v0 adoption failed: %v", err)
	}
	if got := userVersion(t, db); got != 2 {
		t.Fatalf("user_version = %d, want 2", got)
	}
}

func TestUpgradeSkipsBackupWhenPathEmpty(t *testing.T) {
	db, err := sql.Open("sqlite", ":memory:")
	if err != nil {
		t.Fatalf("open memory sqlite: %v", err)
	}
	db.SetMaxOpenConns(1)
	defer db.Close()

	if err := Run(db, "", []Step{stepCreateItems()}); err != nil {
		t.Fatalf("v1 Run failed: %v", err)
	}
	if err := Run(db, "", []Step{stepCreateItems(), stepAddNotesColumn()}); err != nil {
		t.Fatalf("v1->v2 Run with empty path failed: %v", err)
	}
	if got := userVersion(t, db); got != 2 {
		t.Fatalf("user_version = %d, want 2", got)
	}
}

func TestConcurrentRunSerializedWithBeginImmediate(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "concurrent.db")
	db1 := openTestDB(t, dbPath)
	db2 := openTestDB(t, dbPath)

	if err := Run(db1, dbPath, []Step{stepCreateItems()}); err != nil {
		t.Fatalf("v1 Run failed: %v", err)
	}

	steps := []Step{stepCreateItems(), stepAddNotesColumn()}
	errCh := make(chan error, 2)
	go func() { errCh <- Run(db1, dbPath, steps) }()
	go func() { errCh <- Run(db2, dbPath, steps) }()

	for range 2 {
		if err := <-errCh; err != nil {
			t.Fatalf("concurrent Run failed: %v", err)
		}
	}
	if got := userVersion(t, db1); got != 2 {
		t.Fatalf("user_version = %d, want 2", got)
	}
}

func TestRelativePathMigration(t *testing.T) {
	t.Chdir(t.TempDir())
	if err := os.MkdirAll("sub", 0o700); err != nil {
		t.Fatal(err)
	}
	for _, relPath := range []string{"sub/test.db", "./sub/dot.db"} {
		db := openTestDB(t, relPath)
		if err := Run(db, relPath, []Step{stepCreateItems()}); err != nil {
			t.Fatalf("v1 Run(%q) failed: %v", relPath, err)
		}
		if err := Run(db, relPath, []Step{stepCreateItems(), stepAddNotesColumn()}); err != nil {
			t.Fatalf("v2 Run(%q) failed: %v", relPath, err)
		}
		if got := userVersion(t, db); got != 2 {
			t.Fatalf("user_version(%q) = %d, want 2", relPath, got)
		}
	}
}
