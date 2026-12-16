// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/backup"
)

func TestCLIRestoreRefusesWhileAppHoldsTheDataFolder(t *testing.T) {
	parent := t.TempDir()
	dataDir := filepath.Join(parent, "data")
	if err := os.MkdirAll(filepath.Join(dataDir, "notes"), 0o700); err != nil {
		t.Fatal(err)
	}
	note := filepath.Join(dataDir, "notes", "n.md")
	if err := os.WriteFile(note, []byte("original"), 0o600); err != nil {
		t.Fatal(err)
	}
	archive := filepath.Join(parent, "a.zip")
	var out bytes.Buffer
	if err := runBackupCLI([]string{"create", "--data-dir", dataDir, "--out", archive}, &out); err != nil {
		t.Fatalf("create: %v", err)
	}
	if err := os.WriteFile(note, []byte("newer"), 0o600); err != nil {
		t.Fatal(err)
	}

	lock, err := backup.LockDataDir(dataDir)
	if err != nil {
		t.Fatal(err)
	}
	err = runBackupCLI([]string{"restore", archive, "--data-dir", dataDir}, &out)
	if err == nil || !strings.Contains(err.Error(), "tona-app is running") {
		t.Fatalf("restore while locked = %v, want refusal", err)
	}
	if got, _ := os.ReadFile(note); string(got) != "newer" {
		t.Fatalf("data folder was touched: %q", got)
	}
	entries, _ := os.ReadDir(parent)
	for _, e := range entries {
		if strings.Contains(e.Name(), "pre-restore") {
			t.Fatalf("safety copy %q created despite refusal", e.Name())
		}
	}

	lock.Release()
	if err := runBackupCLI([]string{"restore", archive, "--data-dir", dataDir}, &out); err != nil {
		t.Fatalf("restore without lock: %v", err)
	}
	if got, _ := os.ReadFile(note); string(got) != "original" {
		t.Fatalf("restored note = %q", got)
	}
}

func TestSecondServerOnTheSameDataFolderIsRefused(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "data")
	lock, err := backup.LockDataDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer lock.Release()
	err = run(options{dataDir: dir})
	if err == nil || !strings.Contains(err.Error(), "already uses") {
		t.Fatalf("second start = %v, want refusal", err)
	}
}
