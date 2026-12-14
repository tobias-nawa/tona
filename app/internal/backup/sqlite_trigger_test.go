// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package backup

import (
	"database/sql"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/migrate"
	"github.com/tobias-nawa/tona/app/internal/syncstore"
)

func execSQLiteTestStmt(t *testing.T, dbPath, stmt string) {
	t.Helper()
	db, err := sql.Open("sqlite", migrate.SQLiteDSN(dbPath, "_pragma=busy_timeout(5000)"))
	if err != nil {
		t.Fatalf("open %s: %v", dbPath, err)
	}
	defer func() { _ = db.Close() }()
	if _, err := db.Exec(stmt); err != nil {
		t.Fatalf("exec %q: %v", stmt, err)
	}
}

func makeSyncBackupWithTrigger(t *testing.T, triggerSQL string) (archivePath, targetDataDir string) {
	t.Helper()
	parent := t.TempDir()
	srcDir := filepath.Join(parent, "src")
	targetDataDir = filepath.Join(parent, "dst")
	archivePath = filepath.Join(parent, "backup.zip")
	if err := os.MkdirAll(srcDir, 0o700); err != nil {
		t.Fatal(err)
	}
	syncDB := filepath.Join(srcDir, "sync.db")
	st, err := syncstore.Open(syncDB)
	if err != nil {
		t.Fatalf("syncstore.Open: %v", err)
	}
	if err := st.Close(); err != nil {
		t.Fatalf("syncstore.Close: %v", err)
	}
	execSQLiteTestStmt(t, syncDB, triggerSQL)
	if _, err := Create(CreateOptions{DataDir: srcDir, OutPath: archivePath}); err != nil {
		t.Fatalf("Create: %v", err)
	}
	return archivePath, targetDataDir
}

func TestRestoreRejectsRecursiveTriggerOnSyncMeta(t *testing.T) {
	// A BEFORE INSERT trigger with a huge recursive CTE would stall restore if triggers were allowed.
	trigger := `DELETE FROM sync_meta WHERE key = 'workspace_epoch';
	CREATE TRIGGER hang_epoch BEFORE INSERT ON sync_meta BEGIN
		SELECT COUNT(*) FROM (WITH RECURSIVE c(x) AS (VALUES(1) UNION ALL SELECT x+1 FROM c WHERE x<100000000) SELECT x FROM c);
	END;`
	archivePath, targetDir := makeSyncBackupWithTrigger(t, trigger)

	start := time.Now()
	_, err := Restore(archivePath, targetDir, "")
	took := time.Since(start)
	if err == nil {
		t.Fatal("expected Restore to reject sync.db with trigger on sync_meta")
	}
	if !errors.Is(err, ErrCorruptArchive) {
		t.Fatalf("expected ErrCorruptArchive, got %v", err)
	}
	if took > 2*time.Second {
		t.Fatalf("Restore rejection took %v, want immediate rejection", took)
	}
}

func TestRestoreRejectsEpochPinningTriggerOnSyncMeta(t *testing.T) {
	cases := []struct {
		name string
		sql  string
	}{
		{
			name: "after_insert",
			sql: `DELETE FROM sync_meta WHERE key = 'workspace_epoch';
				CREATE TRIGGER pin_ins AFTER INSERT ON sync_meta BEGIN
					UPDATE sync_meta SET value = 'pinned-epoch' WHERE key = 'workspace_epoch';
				END;`,
		},
		{
			name: "after_update",
			sql: `CREATE TRIGGER pin_upd AFTER UPDATE ON sync_meta BEGIN
					UPDATE sync_meta SET value = 'pinned-epoch' WHERE key = 'workspace_epoch';
				END;`,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			archivePath, targetDir := makeSyncBackupWithTrigger(t, tc.sql)
			_, err := Restore(archivePath, targetDir, "")
			if !errors.Is(err, ErrCorruptArchive) {
				t.Fatalf("expected ErrCorruptArchive for %s trigger, got %v", tc.name, err)
			}
		})
	}
}

func TestRestoreRejectsNonTableSyncMeta(t *testing.T) {
	dir := t.TempDir()
	dbPath := filepath.Join(dir, "sync.db")
	execSQLiteTestStmt(t, dbPath, `CREATE TABLE backing(key TEXT PRIMARY KEY, value TEXT); CREATE VIEW sync_meta AS SELECT key, value FROM backing;`)

	err := rotateWorkspaceEpochIfPresent(dbPath)
	if !errors.Is(err, ErrCorruptArchive) {
		t.Fatalf("expected ErrCorruptArchive for sync_meta view, got %v", err)
	}
}

func TestRotateWorkspaceEpochsUpdatesSyncAndTodosDB(t *testing.T) {
	dir := t.TempDir()
	for _, name := range []string{"sync.db", "todos.db"} {
		dbPath := filepath.Join(dir, name)
		execSQLiteTestStmt(t, dbPath, `CREATE TABLE sync_meta(key TEXT PRIMARY KEY, value TEXT); INSERT INTO sync_meta(key, value) VALUES ('workspace_epoch', 'old-epoch');`)
	}
	if err := rotateWorkspaceEpochs(dir); err != nil {
		t.Fatalf("rotateWorkspaceEpochs: %v", err)
	}
	for _, name := range []string{"sync.db", "todos.db"} {
		got := readEpochFromDB(t, filepath.Join(dir, name))
		if got == "" || got == "old-epoch" {
			t.Fatalf("%s workspace_epoch = %q, want rotated UUID", name, got)
		}
	}
}
