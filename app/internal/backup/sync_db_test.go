// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package backup

import (
	"path/filepath"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/syncstore"
)

func seedLiveSyncBackup(t *testing.T, dataDir, outPath string) string {
	t.Helper()
	st, err := syncstore.Open(filepath.Join(dataDir, "sync.db"))
	if err != nil {
		t.Fatalf("syncstore.Open: %v", err)
	}
	initialEpoch, err := st.WorkspaceEpoch()
	if err != nil {
		t.Fatalf("WorkspaceEpoch: %v", err)
	}
	if _, err := st.SyncNoteRev(syncstore.NoteLiveState{
		Path: "Welcome", ContentHash: "abc123", VersionCount: 1, UpdatedAt: "2026-12-10T10:00:00Z",
	}); err != nil {
		t.Fatalf("SyncNoteRev: %v", err)
	}
	res, createErr := Create(CreateOptions{DataDir: dataDir, OutPath: outPath})
	closeErr := st.Close()
	if closeErr != nil {
		t.Fatalf("Close: %v", closeErr)
	}
	if createErr != nil {
		t.Fatalf("Create: %v", createErr)
	}
	if res.FileCount != 1 {
		t.Fatalf("FileCount = %d, want 1 (sync.db)", res.FileCount)
	}
	return initialEpoch
}

func TestBackupIncludesSyncDBAndRotatesSyncEpoch(t *testing.T) {
	parent := t.TempDir()
	dataDir := filepath.Join(parent, "data")
	syncDBPath := filepath.Join(dataDir, "sync.db")
	outPath := filepath.Join(parent, "sync-backup.zip")

	initialEpoch := seedLiveSyncBackup(t, dataDir, outPath)
	ver, err := Verify(outPath, "")
	if err != nil || !ver.Valid || ver.DBCount != 1 || !ver.DBChecksOK {
		t.Fatalf("Verify = (%+v, %v), want valid 1 sqlite db", ver, err)
	}
	restored, err := Restore(outPath, dataDir, "")
	if err != nil {
		t.Fatalf("Restore: %v", err)
	}
	epochAfterRestore := readEpochFromDB(t, syncDBPath)
	if epochAfterRestore == "" || epochAfterRestore == initialEpoch {
		t.Fatalf("sync.db workspace_epoch not rotated on Restore: %q (initial=%q)", epochAfterRestore, initialEpoch)
	}
	if err := RollbackRestore(dataDir, restored.SafetyBackup); err != nil {
		t.Fatalf("RollbackRestore: %v", err)
	}
	epochAfterRollback := readEpochFromDB(t, syncDBPath)
	if epochAfterRollback == "" || epochAfterRollback == initialEpoch || epochAfterRollback == epochAfterRestore {
		t.Fatalf("sync.db workspace_epoch not rotated on RollbackRestore: %q", epochAfterRollback)
	}
}
