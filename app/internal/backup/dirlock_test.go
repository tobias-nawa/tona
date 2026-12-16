// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package backup

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
)

func TestLockDataDirIsExclusiveAndReleasable(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "data")
	first, err := LockDataDir(dir)
	if err != nil {
		t.Fatalf("first lock: %v", err)
	}
	if _, err := LockDataDir(dir); !errors.Is(err, ErrDataDirInUse) {
		t.Fatalf("second lock = %v, want ErrDataDirInUse", err)
	}
	if err := CheckDataDirIdle(dir); !errors.Is(err, ErrDataDirInUse) {
		t.Fatalf("check while held = %v, want ErrDataDirInUse", err)
	}
	first.Release()
	first.Release()
	if err := CheckDataDirIdle(dir); err != nil {
		t.Fatalf("check after release: %v", err)
	}
	again, err := LockDataDir(dir)
	if err != nil {
		t.Fatalf("lock after release: %v", err)
	}
	again.Release()
}

func TestCheckDataDirIdleMissingFolder(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "absent")
	if err := CheckDataDirIdle(dir); err != nil {
		t.Fatalf("missing folder: %v", err)
	}
	if _, err := os.Stat(dir); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("check must not create the folder, stat err = %v", err)
	}
}

func TestLockFileIsNotBackedUp(t *testing.T) {
	if !shouldSkipFile(LockFileName, LockFileName) {
		t.Fatalf("%s must be skipped by backups", LockFileName)
	}
}
