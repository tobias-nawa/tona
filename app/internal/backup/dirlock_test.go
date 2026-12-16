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

func TestLockFileIsSiblingOfDataFolder(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "data")
	l, err := LockDataDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer l.Release()
	if _, err := os.Stat(dir + ".lock"); err != nil {
		t.Fatalf("sibling lock file: %v", err)
	}
	if _, err := os.Stat(filepath.Join(dir, "tona-app.lock")); err == nil {
		t.Fatal("no lock file may live inside the data folder")
	}
}

func TestLockSurvivesInAppRestore(t *testing.T) {
	parent := t.TempDir()
	dir := filepath.Join(parent, "data")
	if err := os.MkdirAll(filepath.Join(dir, "notes"), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "notes", "n.md"), []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	res, err := Create(CreateOptions{DataDir: dir, OutPath: filepath.Join(parent, "a.zip"), AppVersion: "t"})
	if err != nil {
		t.Fatalf("create: %v", err)
	}
	l, err := LockDataDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer l.Release()
	if _, err := Restore(res.Path, dir, ""); err != nil {
		t.Fatalf("in-app restore: %v", err)
	}
	if err := CheckDataDirIdle(dir); !errors.Is(err, ErrDataDirInUse) {
		t.Fatalf("after in-app restore the folder must stay locked, got %v", err)
	}
}
