// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package backup

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
)

// lockSuffix names the advisory lock a running tona-app holds: a sibling of the data folder (<dataDir>.lock), so the
// folder swap of a restore never moves it and it never lands in a backup.
const lockSuffix = ".lock"

// lockPath resolves the folder the same way Restore does, so a symlinked --data-dir maps to one lock.
func lockPath(dataDir string) (string, error) {
	abs, err := filepath.Abs(dataDir)
	if err != nil {
		return "", err
	}
	if real, err := filepath.EvalSymlinks(abs); err == nil {
		abs = real
	}
	return abs + lockSuffix, nil
}

// ErrDataDirInUse means another tona-app process holds the data folder.
var ErrDataDirInUse = errors.New("tona-app is running on this data folder")

// DirLock is an exclusive advisory lock on a data folder, held until Release or process exit.
type DirLock struct{ f *os.File }

// LockDataDir takes the data folder lock without blocking. It creates the folder when missing and returns
// ErrDataDirInUse when another process holds the lock.
func LockDataDir(dataDir string) (*DirLock, error) {
	if err := os.MkdirAll(dataDir, 0o700); err != nil {
		return nil, fmt.Errorf("create data directory: %w", err)
	}
	path, err := lockPath(dataDir)
	if err != nil {
		return nil, fmt.Errorf("resolve data directory: %w", err)
	}
	f, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR, 0o600)
	if err != nil {
		return nil, fmt.Errorf("open lock file: %w", err)
	}
	if err := lockFile(f); err != nil {
		_ = f.Close()
		if errors.Is(err, errLockHeld) {
			return nil, ErrDataDirInUse
		}
		return nil, fmt.Errorf("lock data directory: %w", err)
	}
	return &DirLock{f: f}, nil
}

// Release drops the lock. It is safe to call on a nil lock and more than once.
func (l *DirLock) Release() {
	if l == nil || l.f == nil {
		return
	}
	unlockFile(l.f)
	_ = l.f.Close()
	l.f = nil
}

// CheckDataDirIdle returns ErrDataDirInUse when a running tona-app holds the folder. A missing folder is idle. The lock
// is released again before returning.
func CheckDataDirIdle(dataDir string) error {
	if _, err := os.Stat(dataDir); err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		return err
	}
	l, err := LockDataDir(dataDir)
	if err != nil {
		return err
	}
	l.Release()
	return nil
}
