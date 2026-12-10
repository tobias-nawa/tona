// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/backup"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/schedule"
)

func TestWorkspaceRuntimeRollsBackRestoreWhenReopenFails(t *testing.T) {
	parent := t.TempDir()
	dataDir := filepath.Join(parent, "data")
	outDir := filepath.Join(parent, "out")
	eng, err := engine.New("http://127.0.0.1:1", "")
	if err != nil {
		t.Fatal(err)
	}
	rt, err := newWorkspaceRuntime(workspaceDeps{
		dataDir:        dataDir,
		eng:            eng,
		schedApprovals: &schedule.Approvals{},
	})
	if err != nil {
		t.Fatalf("newWorkspaceRuntime: %v", err)
	}
	t.Cleanup(rt.close)

	marker := filepath.Join(dataDir, "marker.txt")
	if err := os.WriteFile(marker, []byte("v1"), 0o600); err != nil {
		t.Fatal(err)
	}
	created, err := backup.Create(backup.CreateOptions{DataDir: dataDir, OutPath: outDir})
	if err != nil {
		t.Fatalf("backup.Create: %v", err)
	}
	if err := os.WriteFile(marker, []byte("v2-live"), 0o600); err != nil {
		t.Fatal(err)
	}

	calls := 0
	rt.openFn = func(deps workspaceDeps) (*workspaceState, error) {
		calls++
		if calls == 1 {
			return nil, errors.New("simulated corrupt restored schema")
		}
		return openWorkspace(deps)
	}

	apply, restoreErr := rt.withClosedStores(func() (func() error, error) {
		res, err := backup.Restore(created.Path, dataDir, "")
		if err != nil {
			return nil, err
		}
		safety := res.SafetyBackup
		return func() error { return backup.RollbackRestore(dataDir, safety) }, nil
	})
	if restoreErr == nil {
		t.Fatal("expected error when reopening restored workspace fails")
	}
	if apply == nil {
		t.Fatal("expected apply callback for rolled-back previous workspace")
	}
	got, err := os.ReadFile(marker)
	if err != nil || string(got) != "v2-live" {
		t.Fatalf("marker after rollback = %q (err=%v); want v2-live", string(got), err)
	}
	if rt.current == nil {
		t.Fatal("expected rt.current to be reopened on previous workspace")
	}
}
